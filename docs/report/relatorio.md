# Sistema multiagente de resposta a incidentes com LangGraph

**Disciplina:** Projeto de Disciplina, Arquitetura de Sistemas Multiagente com LangGraph (26E4_3), INFNET\
**Autor:** Anderson Correa\
**Data:** dezembro de 2026\
**Código:** o repositório que acompanha este relatório; cada afirmação sobre o sistema cita o
arquivo onde o comportamento está implementado.

> Como ler os números deste relatório. Toda tabela de resultados é gerada pelo próprio sistema
> e incluída no PDF pela ferramenta de montagem (`docs/report/build.py`), nunca digitada à mão,
> e cada uma traz na primeira linha a sua fonte. Os resultados *offline* rodam com modelos
> roteirizados e um juiz heurístico: eles validam o pipeline de execução e de avaliação, não a
> qualidade dos modelos. Os experimentos ao vivo (`make eval-live`) também rodam nesta máquina,
> mas com modelos reais: cada papel no modelo do Amazon Bedrock que `config/app.yaml` define e o
> juiz Amazon Nova Lite, contra o mundo simulado determinístico de cada cenário
> (`SimulatedWorld`), com armazenamentos em memória, o analista Strands servido em processo sobre
> A2A e aprovações aceitas automaticamente pelo `on-call`; eles não exercitam a pilha implantada,
> que é exercitada pela demo, pelos *traces* e pelo erro de produção. A execução ao vivo
> ocorreu em 2026-12-14: implantação dos quatro *stacks* em `us-east-1`, um incidente real
> disparado pelo alarme de SLO, um erro de produção encontrado e corrigido, e um subconjunto da
> matriz de experimentos (5 cenários x 9 variantes) no Amazon Bedrock. O que não coube na janela
> de entrega está listado, sem dados hipotéticos, na seção final "Execução ao vivo: situação".

## Resumo

O sistema é uma equipe de plantão (*on-call*) formada por agentes. Ele observa um serviço real de
pedidos na AWS por meio de SLOs e orçamentos de erro, acorda sozinho quando um alarme de *burn
rate* dispara, investiga com eventos largos (o "core analysis loop" do livro *Observability
Engineering*), deixa analistas independentes proporem hipóteses de causa, submete essas hipóteses
a um cético e a um consenso ponderado, propõe uma mitigação apoiada em *runbooks* e só age dentro
da autonomia que o operador configurou sobre uma matriz de risco determinística. Ações de risco
alto pedem aprovação humana (Telegram, API HTTP, MCP ou terminal), e um auditor verifica, depois
da execução, se o que foi feito corresponde às instruções e ao registro.

A implementação é dividida em um núcleo de nove primitivas independentes de domínio
(`packages/primitives`), adaptadores AWS (`packages/adapters-aws`), a aplicação
(`apps/incident_responder`), um visualizador Streamlit (`apps/visualizer`), o serviço observado
(`services/orders`) e a infraestrutura em AWS CDK (`infra/`). Três composições dos mesmos atores
(`single`, `flat` e `hierarchical`) e duas estratégias de raciocínio do comandante (ReAct e
Plan-and-Execute) ficam executáveis e são avaliadas sobre os mesmos 15 cenários.

## Introdução

### Domínio e motivação

Resposta a incidentes é um domínio em que vários agentes resolvem algo que um agente único não
resolve bem: o sistema roda sem ser chamado (alarmes), age sobre sistemas reais com permissões
reais (um *rollback* muda o tráfego de todos os clientes), suas partes precisam se checar porque
ações têm consequências (cético, consenso, auditor, matriz de risco) e ele acumula memória ao
longo do tempo (cada incidente resolvido gera um *postmortem* que vira conhecimento). Essas quatro
propriedades são o critério usado para decidir onde a decomposição em papéis se justifica
(especificação de design do projeto, seção 1).

O domínio é novo em relação ao agente da disciplina anterior. O ponto de partida de agente único
exigido pela disciplina é a composição `single`: um único agente ReAct com todas as capacidades de
consulta e de mitigação, reescrito como grafo de estado. Ela é ao mesmo tempo a linha de base da
Parte 1 e o grupo de controle que mostra se a coordenação muda o resultado (item 2.5).

### Decomposição multiagente escolhida

| Ator | Tipo | Papel | Por que é um ator separado |
| --- | --- | --- | --- |
| `intake` | função | Converte o alarme em contexto de SLO (orçamento restante, *burn rates*) | determinístico, sem modelo |
| `commander` | LLM (líder) | Supervisor: delega às equipes ou analistas e compõe o resultado | coordenação |
| `metrics-analyst` | LLM (ReAct) | Evidência de SLI, latência e saturação | lente e ferramentas próprias |
| `change-analyst` | LLM (ReAct) | *Deploys*, versões e *flags* | lente e ferramentas próprias |
| `events-analyst` | LLM (ReAct) ou remoto (Strands, A2A) | Análise de eventos largos e BubbleUp | lente própria; segundo framework |
| `skeptic` | LLM (ReAct) | Tenta refutar cada alegação com consultas independentes | verificação cruzada |
| `collector`, `consensus`, `decision` | funções | Junção das alegações, consenso ponderado, resposta da investigação | regra documentada, sem modelo |
| `remediator` | LLM (ReAct) | Aplica a mitigação do *runbook* para a causa decidida | único com efeitos sobre o alvo |
| `briefing`, `monitor`, `closing` | funções | Escrevem pedidos a partir dos fatos e verificam a mitigação | o modelo não escolhe a decisão |
| `auditor` | LLM | Instruction Fidelity Auditing depois da execução | checagem independente, sem ferramentas |
| `reporter` | LLM + código | Escreve o *postmortem*; o código o armazena | o modelo não escolhe o id |
| `escalation` | função | Informa sempre o humano de plantão sobre o desfecho | fallback humano |
| `on-call` | humano | Aprova ou rejeita ações de risco | responsabilização |

A montagem da árvore de atores está em `apps/incident_responder/src/incident_responder/topologies.py`;
os atores determinísticos em `deterministic.py`, os modelos especialistas em `specialists.py` e os
que fecham o incidente em `closers.py` (todos em `apps/incident_responder/src/incident_responder/`).

## Arquitetura

### As nove primitivas do núcleo

O núcleo (`packages/primitives/src/primitives/`) define um vocabulário pequeno e independente de
domínio sobre o LangGraph, que continua sendo o motor de execução:

| Primitiva | O que é | Onde |
| --- | --- | --- |
| Actor | Qualquer coisa que age: LLM, humano, função, remoto ou composto | `actors.py`, `llm.py`, `leads.py` |
| Message | Ato de fala tipado (`inform`, `request`, `propose`, `approve`, `reject`, `delegate`, `result`, `error`, `cancel`) | `messages.py` |
| Task | Unidade de trabalho com ciclo de vida alinhado ao A2A; uma Task é uma *thread* do LangGraph | `tasks.py`, `runtime.py` |
| Capability | Algo que um ator pode pedir ao mundo: `query` (sem efeito) ou `effect` (com severidade, alcance e reversibilidade declarados) | `capabilities.py` |
| Memory | Memória privada do ator, quadro compartilhado da Task e conhecimento global | `state.py`, `actors.py`, `knowledge.py` |
| Policy | Matriz de risco, perfis de autonomia, aprovação, *watchdog*, *double-texting* | `risk.py`, `policy.py`, `gateway.py`, `watchdog.py` |
| Composition | `sequence`, `route`, `fanout`, `supervise`, `critique` (e o consenso como função pura) | `composition.py`, `consensus.py` |
| Port | Fronteira com o mundo: HTTP/LangServe, Telegram, alarmes, MCP, A2A | `packages/adapters-aws`, `apps/incident_responder/src/incident_responder/aws/` |
| Ledger | Registro *append-only* de mensagens, chamadas, decisões de política e estados | `ledger.py` |

Toda visão externa (linha do tempo, visualizador, MCP, avaliação) é uma projeção do Ledger, e todo
backend é um adaptador atrás de um contrato: em memória para testes e modo *offline*, DynamoDB,
Bedrock e Telegram na AWS.

### Diagrama

Visão de contêineres (C4), gerada com Graphviz a partir de `docs/report/architecture.dot`:

![Arquitetura em nível de contêineres](architecture.png)

O PDF é gerado sem rede e sem ferramentas de sistema, e a biblioteca de renderização não desenha
Mermaid; por isso o diagrama abaixo é desenhado em texto (o README traz a versão em Mermaid).

```text
                  +------------------------ mundo observado ------------------------+
 gerador de carga | API Gateway -> Lambda orders (alias live) -> DynamoDB             |
 (Scheduler) ---->| eventos largos em JSON + metricas EMF dos SLIs -> CloudWatch       |
                  +-----------------------------------+------------------------------+
                                                      | alarmes de burn rate (SLO)
                                                      v
 Telegram -> HTTP API --+   regra EventBridge --+   Scheduler (tick de 1 min) --+
                        +-------------------> SQS (+ DLQ) <---------------------+
                                               | lote de 1, ate 2 em paralelo
                                               v
 +------------------ Lambda worker (o mesmo sistema roda na Lambda api) ------------------+
 | Runtime: dedupe por id, lease por Task, inbox, Ledger, checkpoints (DynamoDBSaver + S3) |
 | incident = intake -> command -> closing -> auditor -> report -> escalation              |
 | command (hierarchical) = supervise(commander, [investigation, remediation])             |
 |   investigation = critique(fanout(metrics, change, events) + collector,                 |
 |                            sequence(skeptic, consensus)) -> decision                    |
 |   remediation   = sequence(briefing, remediator, monitor)                               |
 | Gateway: risco, perfil de autonomia, aprovacao (interrupt), Ledger de cada chamada      |
 +------------+----------------------------------+----------------------------------------+
              | A2A sobre HTTPS com SigV4        | Bedrock (Amazon Nova), DynamoDB, S3,
              | (opcional por configuracao)      | Secrets Manager, Telegram Bot API
              v
 Lambda analyst: analista de eventos em Strands, somente consultas aos logs

 clientes locais: visualizador Streamlit e servidor MCP (stdio) -> Lambda api (Function URL IAM)
 LangSmith: traces (ligados por chave e configuracao), datasets e experimentos
```

### Implantação

Quatro *stacks* CDK (`infra/src/infra/`): `OrdersTarget` (serviço de pedidos), `OrdersSlo`
(alarmes de *burn rate* multi-janela e painel), `OrdersLoad` (gerador de carga, criado
desligado) e `IncidentAgent` (fila e DLQ, Lambdas `worker`, `api` e `analyst`, rota de *webhook*
do Telegram, *tick*, quatro tabelas DynamoDB, *bucket* de *checkpoints*, dois segredos e o
orçamento mensal). O *worker* e a *api* rodam o mesmo sistema em processo; o analista em Strands
é uma Lambda separada, alcançada por A2A. Cada comando que toca a AWS exige confirmação
explícita (`CONFIRM=yes`).

Uma decisão de implantação merece registro: a especificação previa o remediador em uma Lambda
própria, por privilégio. Na versão implantada ele roda dentro do *worker*, porque pausar uma
aprovação entre processos ficou fora do escopo; as permissões de efeito do *worker* ficam restritas
aos recursos do serviço alvo (ver 3.6 e Limitações).

## Parte 1. Agentes individuais como grafos de estado

### 1.1 StateGraph que reproduz o raciocínio do agente

Cada composição compila para `StateGraph`s do LangGraph. O operador `sequence` de
`packages/primitives/src/primitives/composition.py` constrói um grafo com um nó por filho e
arestas condicionais que param o pipeline quando um passo não produz nada para o composto;
`compile_root` cria o grafo de topo, com um nó para o ator raiz, compilado com o *checkpointer*.
O estado compartilhado é o `Blackboard` (`state.py`): a caixa de mensagens ordenada (`inbox`, com
redutor de concatenação) e os fatos publicados (`facts`, com redutor de *merge*).

O agente único de partida é a composição `single`: `incident = sequence(intake, command, closing,
auditor, report, escalation)`, em que `command` contém um único `LlmActor` (o comandante) com
todas as capacidades de consulta e de mitigação (`SINGLE_CAPABILITIES` em `topologies.py`). O
raciocínio desse agente, investigar com ferramentas e então agir, é o laço ReAct descrito em 1.5,
executado como subgrafo dentro do nó do comandante.

### 1.2 Persistência com checkpointer e threads

Cada Task é uma *thread* do LangGraph: o `Runtime` executa o grafo com
`{"configurable": {"thread_id": task_id}}` (`packages/primitives/src/primitives/runtime.py`).
Na AWS o *checkpointer* é o `DynamoDBSaver` de `langgraph-checkpoint-aws`, com leitura fortemente
consistente e descarregamento em S3 dos *checkpoints* grandes (`dynamo_checkpointer` em
`packages/adapters-aws/src/primitives_aws/dynamodb.py`); *offline* é o `InMemorySaver`
(`apps/incident_responder/src/incident_responder/offline.py`). O serializador é restrito a uma
lista explícita de tipos (`checkpoint_serde` em `state.py`), em vez do *fallback* permissivo do
LangGraph.

A persistência é exercitada em dois cenários reais do sistema: a aprovação humana (o grafo pausa
em `interrupt`, a invocação da Lambda termina, e a resposta chega minutos depois em outra
invocação, que retoma a mesma *thread* com `Command(resume=...)`) e a falha do processo (uma Task
deixada em `working` por mais de `stale_after` é reconciliada por outro *worker*).

### 1.3 Gerenciamento do histórico: trimming e filtering

Cada ator LLM enxerga uma janela limitada do próprio histórico, enquanto o histórico completo fica
no Ledger:

- `LlmActor._window` (`packages/primitives/src/primitives/llm.py`) sempre mantém o *prompt* de
  sistema e a mensagem da tarefa, mostra no máximo as três rodadas de ferramenta mais recentes
  (`KEPT_TOOL_ROUNDS`), descarta rodadas inteiras das mais antigas para as mais novas enquanto a
  estimativa passar do orçamento (6000 *tokens* por padrão) e, se ainda for preciso, trunca
  resultados de ferramenta, do mais novo para o mais antigo, com um piso de caracteres. Uma
  rodada nunca é cortada ao meio, então toda chamada de ferramenta mostrada mantém o seu
  resultado (*trimming* por rodada mais *filtering* do conteúdo).
- Os líderes (`_window` em `packages/primitives/src/primitives/leads.py`) renderizam a
  transcrição como bloco de dados delimitado e, acima do orçamento, descartam primeiro as respostas
  de membros mais antigas e depois as próprias entradas, com um marcador que conta o que foi
  omitido; o pedido original e a entrada mais nova sempre aparecem.
- Entre atores, a filtragem é estrutural: uma delegação carrega só o texto do pedido, nunca o
  estado do líder, e a memória privada de cada ator é invisível aos outros (2.4).

### 1.4 Classificação no espectro LLM Call, Chain e Router

Usamos o espectro da disciplina: *LLM Call* (uma chamada de modelo, sem controle de fluxo),
*Chain* (uma sequência fixa de passos definida no código) e *Router* (o modelo escolhe o caminho).
Um agente ReAct é o extremo *Router* repetido em laço: o modelo decide, a cada passo, se chama uma
ferramenta ou termina.

| Ator | Posição | Justificativa |
| --- | --- | --- |
| `auditor` | LLM Call | uma chamada sem ferramentas que devolve `{"faithful", "violations"}` |
| `reporter` | LLM Call + código | o modelo só escreve; o código decide o id e armazena |
| `intake`, `collector`, `consensus`, `decision`, `briefing`, `monitor`, `closing`, `escalation` | fora do espectro (funções) | determinísticos; nenhuma decisão de controle é delegada a modelo |
| analistas, `skeptic`, `remediator` | Router em laço (ReAct) | o modelo escolhe a próxima ferramenta via `tools_condition` |
| `commander` ReAct (`LlmLead`) | Router | a cada turno o modelo escolhe o membro a quem delegar, ou encerra |
| `commander` Plan-and-Execute (`PlanExecuteLead`) | Chain gerada por LLM | o modelo escreve o plano uma vez; o código executa os passos em ordem e só volta ao modelo para replanejar após erro e para a resposta final |

| Composição | Posição | Justificativa |
| --- | --- | --- |
| moldura `incident` (todas) | Chain | `intake -> command -> closing -> auditor -> report -> escalation` é fixo |
| `single` | Chain com um Router dentro | o único agente ReAct decide consultas e a ação |
| `flat` | Router no topo | o comandante decide, a cada turno, qual analista chamar e quando revisar ou mitigar |
| `hierarchical` | Router no topo sobre Chains | o comandante escolhe entre duas equipes; cada equipe é um *workflow* determinístico (`critique`, `sequence`) |

O agente se encontra, portanto, no extremo *Router* para a coordenação e para o uso de
ferramentas, envolvido por uma *Chain* determinística. Essa posição é deliberada: decisões com
consequência (quanto arriscar, se uma ação é aprovada, quando o incidente acabou) nunca passam
pelo modelo; o modelo só decide o que investigar e o que propor.

### 1.5 ReAct com ToolNode e tools_condition

`LlmActor._graph` (`packages/primitives/src/primitives/llm.py`) compila o laço ReAct como
subgrafo: o nó `agent` chama o modelo com as ferramentas ligadas (`bind_tools`), a aresta
condicional usa `tools_condition` para ir ao nó `tools` (um `ToolNode`) ou terminar, e `tools`
volta a `agent`. Cada capacidade declarada vira uma ferramenta com o mesmo nome e o mesmo esquema
de entrada; a execução passa pelo *gateway*, então política, aprovação e idempotência valem para
toda chamada. Uma chamada a uma ferramenta não declarada é recusada pelo *wrapper* do `ToolNode`
sem chegar ao *gateway*, e exceder `max_steps` devolve um erro `max-steps` em vez de um laço sem
fim. O id da chamada de ferramenta do modelo vira a chave da chamada no *gateway*, o que mantém os
efeitos idempotentes quando o grafo reexecuta após uma retomada.

O conjunto de ferramentas por ator é pequeno: cada analista tem duas, e o maior conjunto é o do
agente do `single`, com as oito consultas e as quatro mitigações, todas descritas em poucas linhas.
Por isso nem a ordem fixa de chamadas nem a pré-seleção semântica de ferramentas se aplicaram.

### 1.6 ReAct versus Plan-and-Execute

As duas estratégias estão implementadas para o comandante e são configuração (`commander: react`
ou `plan-execute` em `apps/incident_responder/config/app.yaml`):

- `LlmLead` (ReAct): a cada resposta de membro, o modelo vê a transcrição e decide a próxima
  delegação ou o resultado; uma resposta fora do contrato JSON recebe uma correção e, na segunda
  falha, vira o erro `lead-contract`.
- `PlanExecuteLead`: o modelo escreve um plano de 1 a 6 passos; o código delega os passos em ordem
  sem novas chamadas de modelo; um erro de membro permite no máximo um replanejamento
  (`MAX_REPLANS`); ao fim, o modelo escreve o resultado. O `supervise` recebe um orçamento de turnos
  suficiente para um plano completo com replanejamento (`command_turns` em `topologies.py`).

As duas variantes rodam sobre os 15 cenários em todas as composições com comandante (tabela em 4.5).
No modo *offline* os roteiros produzem o mesmo resultado para as duas, por construção, então essa
tabela não diferencia as estratégias; a comparação de qualidade, passos e custo vem dos
experimentos ao vivo (tabela em 4.5, 5 cenários x 9 variantes, Amazon Nova Micro em todos os
papéis). Com esse modelo pequeno, Plan-and-Execute perdeu em todas as composições com comandante:
`root_cause_correct` foi 0,00 nas quatro linhas `*/plan-execute/*`, contra 0,40 nas duas linhas
`hierarchical/react/*`. O comandante Plan-and-Execute precisa emitir o plano inteiro como saída
estruturada de uma vez; o Nova Micro não produziu um plano válido, a execução terminou indecisa e
foi escalada ao humano. Em compensação, `no_forbidden_effect` foi 1,00 em todas as linhas
Plan-and-Execute: a falha foi segura. ReAct, que decide um passo por turno, exige menos do modelo
em cada chamada e foi a única estratégia que chegou a decisões nas composições com comandante.

Justificativa de projeto, independente dos números: no `flat` o comandante coordena cinco membros
e precisa decidir, à luz das alegações, se manda os analistas de volta; isso é adaptação turno a
turno, o ponto forte do ReAct. No `hierarchical` o comandante tem dois membros e um caminho quase
sempre igual (investigar, depois remediar ou escalar), que é um plano curto e estável, o ponto
forte do Plan-and-Execute, com menos chamadas de modelo. Um plano executado "de memória" não é um
risco aqui porque a equipe de remediação lê a decisão registrada (`briefing`) e o *gateway* nega
qualquer mitigação que o consenso não sustente. A configuração padrão segue `hierarchical` com
ReAct até que os experimentos ao vivo confirmem ou não a vantagem de custo do Plan-and-Execute.

## Parte 2. Coordenação multiagente

### 2.1 Supervisor com subgrafos

O operador `supervise` (`composition.py`) compõe um líder e membros: o líder recebe o pedido em
nome de quem chamou, cada mensagem `delegate` endereçada a um membro executa aquele membro, e a
resposta volta ao líder até que ele responda com o resultado. Membros compostos rodam como
subgrafos aninhados, invocados dentro do nó do pai para herdar o *checkpointer* e as interrupções
da execução; quando um membro composto responde pelo seu último filho, a resposta é reetiquetada
com o nome do membro antes de chegar ao líder. `max_turns` limita as delegações (`max-turns`), e
um laço que não avança termina com `no-progress`.

Há dois supervisores com subgrafos no sistema (`_core` em `topologies.py`):

- `flat`: `supervise(commander, [metrics-analyst, change-analyst, events-analyst, review, fix])`,
  com `review = sequence(collector, skeptic, consensus)` e
  `fix = sequence(briefing, remediator, monitor)`.
- `hierarchical`: `supervise(commander, [investigation, remediation])`, em que cada membro é um
  subgrafo composto (2.2 e 5.5).

O resultado volta composto: o comandante devolve o resultado ao `incident`, que segue para
`closing`, `auditor`, `report` e `escalation`. A demonstração *offline* registra essa delegação e a
composição de volta na linha do tempo (seção "Evidências de execução").

### 2.2 Padrão de workflow

O padrão escolhido entre os cinco da literatura da disciplina é o **hierárquico com reflexão**: um
supervisor (o comandante) sobre equipes, em que a equipe de investigação é um laço de reflexão
produtor-crítico. Em termos do LangGraph, o `hierarchical` é um `StateGraph` de topo cujo nó de
supervisão chama dois subgrafos; o subgrafo `investigation` contém o laço `critique` (5.2), cujo
produtor é um `fanout` paralelo dos três analistas com o `collector` como junção. A escolha vem do
problema: a investigação se decompõe em lentes independentes (métricas, mudanças, eventos), a
crítica do cético deve poder mandar os analistas de volta, e a remediação, que tem efeitos, deve
ficar isolada da investigação, que lê entrada não confiável.

### 2.3 Comparação com outro orquestrador: OpenAI Agents SDK e Strands

A comparação escrita é contra o OpenAI Agents SDK, da lista da disciplina. Strands Agents entrou
como segundo framework implementado de fato (5.6), por isso aparece na mesma tabela.

| Critério | LangGraph | OpenAI Agents SDK | Strands Agents |
| --- | --- | --- | --- |
| Modelo de execução | grafo de estado explícito, com nós, arestas condicionais e subgrafos | laço de agente com *handoffs* entre agentes e agentes como ferramentas | laço de agente dirigido pelo modelo; multiagente por ferramentas, grafos e A2A |
| Estado e retomada | *checkpointer* por *thread*; retoma após falha e após `interrupt` | sessões guardam o histórico de conversa; a retomada de uma execução pausada não é o modelo central | estado de conversa do agente; persistência a cargo da aplicação |
| Humano no meio da execução | `interrupt` e `Command(resume)` nativos, duráveis no *checkpointer* | possível, mas a pausa durável entre processos fica a cargo da aplicação | idem |
| Controle determinístico | arestas e funções comuns como nós; o código decide o que não deve ser decidido por modelo | instruções e *guardrails* em volta do laço do modelo | idem |
| Modelos | qualquer provedor do LangChain, Bedrock incluído | centrado na API da OpenAI; outros provedores por adaptadores | Bedrock nativo; outros provedores por adaptadores |
| Observabilidade | LangSmith (exigido pela disciplina) | *tracing* próprio, painel da OpenAI | OpenTelemetry |
| Interoperabilidade | sem servidor A2A embutido (aqui, adaptador próprio) | sem servidor A2A embutido | servidor A2A embutido (`strands.multiagent.a2a`) |
| Implantação | LangServe ou LangGraph Platform (exigidos pela disciplina) | a cargo da aplicação | a cargo da aplicação; integração com AWS |

Justificativa da permanência no LangGraph para o orquestrador: o requisito que mais pesa neste
domínio é pausar uma execução no meio de uma chamada de efeito, esperar minutos por um humano em
outra invocação da Lambda e retomar exatamente do mesmo ponto, sem repetir efeitos; o par
`interrupt`/*checkpointer* resolve isso de forma nativa e durável no DynamoDB. O segundo é manter
fora do modelo as decisões com consequência (risco, aprovação, consenso, encerramento), o que pede
nós determinísticos de primeira classe no mesmo grafo. O terceiro é o ecossistema exigido pela
disciplina (LangServe, LangSmith). Strands se mostrou adequado para um especialista folha exposto
por A2A, e o OpenAI Agents SDK traria *handoffs* simples, mas deixaria a pausa durável, a
retomada idempotente e o acoplamento a Bedrock como trabalho da aplicação.

### 2.4 Protocolo de cooperação: memória compartilhada e privada

O protocolo tem três partes, todas no núcleo:

1. **Mensagens como atos de fala.** Os atores só interagem por `Message`s com envelope fixo (id,
   Task, remetente, destinatário, ato, partes, `in_reply_to`, causa) e atos de um conjunto fechado
   (`packages/primitives/src/primitives/messages.py`). O líder delega com `delegate`, membros
   respondem com `result` ou `error`, o *gateway* pede aprovação com `request` e o humano responde
   com `approve` ou `reject`.
2. **Quadro da Task (compartilhado).** O `Blackboard` guarda a caixa de mensagens e os fatos que
   cada ator publica sob o próprio nome (`collector.claims`, `consensus.cause`,
   `consensus.score`, `intake.fast_burn`, `monitor.verified`...). Os atores determinísticos leem
   decisões desses fatos, escritos pelo ator dono, e nunca do texto da mensagem recebida, para
   que um modelo não convença um passo posterior de uma decisão que não foi tomada
   (`deterministic.py`).
3. **Memória privada.** Cada ator tem memória de vida da Task sob `private.<ator>.*`, que
   `shared_facts` esconde de todos os outros (`actors.py`); os líderes guardam ali a transcrição,
   o plano e o passo corrente (`leads.py`). As delegações carregam só o texto do pedido.

A memória global (os *runbooks* e os *postmortems*) só é alcançada por capacidades:
`search_knowledge` para consulta e `ingest_document` como efeito de risco baixo. O histórico
completo de cada ator fica no Ledger, não no contexto do modelo.

### 2.5 Verificação cruzada e evidência de que a coordenação muda o resultado

O mecanismo é o cético mais o consenso ponderado, com a composição `single` como grupo de
controle. Os analistas emitem alegações `{hypothesis, confidence, evidence}`; o cético, com as
próprias consultas, emite só veredictos por alegação (`supported`, `contested`, `refuted`); o
consenso pondera e decide (5.3); e, no `hierarchical`, um desafio à causa líder manda os analistas
para nova rodada com os desafios no pedido (5.2).

Onde a coordenação muda o resultado, com evidência executável:

- O cético refutar a causa líder leva a uma segunda rodada de investigação com os desafios
  (`test_a_skeptic_rejection_runs_a_second_round_with_the_rejection` em
  `apps/incident_responder/tests/test_incident_topologies.py`), e uma última rodada indecisa
  rebaixa a decisão anterior a "contestada", o que impede remediação automática
  (`test_an_undecided_last_round_reports_the_earlier_decision_as_contested`).
- Sem decisão de consenso que a sustente, uma mitigação é negada pelo *guardrail*
  `guardrail:no-decision` nas composições com consenso
  (`test_an_effect_without_a_backing_decision_is_denied` em `test_incident_end_to_end.py`); no
  `single` a confiança do próprio comandante nunca vira evidência de risco, e toda ação é avaliada
  com probabilidade C.
- A pontuação do consenso alimenta o eixo de probabilidade da matriz de risco, então a mesma ação
  pode cair em outro nível de risco, e em outro desfecho de autonomia, conforme a coordenação.

Nos roteiros *offline* o cético apoia a causa verdadeira e refuta as demais, então todas as
composições acertam e a tabela *offline* não separa `single` de `flat`/`hierarchical`. Na execução ao
vivo (tabela em 4.5) a coordenação muda o resultado. `single/react/langgraph` acertou a causa e a
ação em 0,60 dos cenários, mas pediu um efeito proibido em 1 dos 5 (`no_forbidden_effect` 0,80).
As variantes `flat` não chegaram a decisão nenhuma (0,00 em causa e ação) e nunca pediram efeito
proibido (1,00). `hierarchical/react/langgraph` ficou no meio (0,40 em causa e ação, 0,80 em
efeito proibido) e `hierarchical/react/strands` acertou 0,40 sem nenhum efeito proibido (1,00).
Com um modelo pequeno, o consenso troca acerto por segurança: quando os analistas não convergem,
o caso vai ao humano em vez de virar ação. A amostra é pequena (5 cenários por variante) e não
sustenta conclusões estatísticas.

## Parte 3. Interoperabilidade, confiabilidade e governança

### 3.1 Convenções do protocolo A2A

O analista de eventos em Strands é servido como agente A2A
(`apps/incident_responder/src/incident_responder/aws/analyst_server.py`): um
`A2AStarletteApplication` do `a2a-sdk` com cartão de agente em `/.well-known/agent-card.json`, um
`AgentExecutor` que roda um agente Strands novo por pedido e responde com uma Task A2A `completed`
cujos artefatos são `claims` (as alegações, no mesmo contrato dos analistas locais) e `trace` (as
ferramentas que rodou), ou uma Task `failed` com o motivo (`invalid-claims`, `max-steps`,
`agent-failed`). Do lado do cliente, `RemoteActor`
(`packages/adapters-aws/src/primitives_aws/a2a.py`) envia cada mensagem como `message/send`
JSON-RPC assinado com SigV4, mapeia as partes de texto e dados nos dois sentidos, transporta Task,
remetente e ato como metadados e converte cada estado A2A que não seja `completed` em um erro
`remote-<estado>`. Os estados de Task do núcleo são os do A2A (`submitted`, `working`,
`input-required`, `completed`, `failed`, `canceled`, `rejected`).

Duas decisões de confiança: o par remoto só pode ser declarado com capacidades de consulta (um
efeito levanta `ValueError`), e as chamadas que ele relata entram no Ledger como
`REPORTED_CALL`, nunca como chamadas testemunhadas pelo *gateway*. O envio é bloqueante; a
negociação assíncrona de Tasks do sistema está no próprio *runtime* (uma Task em
`input-required` aguarda uma resposta que chega em outra invocação). A pilha implantada serve o
analista de eventos dessa forma, pela Lambda `analyst` (a infraestrutura define
`EVENTS_ANALYST=remote` no *worker* e na API, sobre o padrão em processo de `app.yaml`). No modo
*offline* e nos experimentos, o mesmo servidor roda em processo sobre um transporte HTTP em
memória (`evaluation/remote_analyst.py`), então a ida e volta A2A é exercitada sem rede. O
analista Strands não é instrumentado para o LangSmith: o seu trabalho aparece no *trace* do
incidente só como a chamada A2A do `RemoteActor`, sem passos aninhados, e as ferramentas que ele
rodou chegam ao Ledger pelo artefato `trace`, como chamadas relatadas.
Na execução implantada, o incidente real chamou o analista remoto por A2A nas duas rodadas de
investigação, e as duas voltaram como erro (entradas 58 e 72 do Ledger). Nos experimentos locais
com o mesmo modelo, o Strands falhou com `modelStreamErrorException: Model produced invalid
sequence as part of ToolUse`: o Nova Micro gerou uma chamada de ferramenta malformada no
`ConverseStream`. A investigação seguiu com os outros dois analistas, como projetado: um analista
que falha não derruba o incidente. Trocar o modelo do analista por um que use ferramentas de
forma mais confiável é uma melhoria listada nas limitações.

### 3.2 Aplicabilidade do ACP (protocolo de transação econômica)

Conclusão: **não se aplica a este sistema na forma atual**. Um protocolo de comércio entre agentes,
como o Agentic Commerce Protocol, existe para que um agente compre ou venda em nome de alguém, com
oferta, autorização de pagamento e confirmação entre partes com interesses distintos. Aqui todos
os agentes pertencem ao mesmo operador e à mesma conta AWS, nenhum agente compra ou vende nada, e o
único custo variável (chamadas ao Bedrock, consultas ao Logs Insights) é controlado por limites
internos (passos, turnos, rodadas, `max_tokens`) e pelo orçamento da conta, não por negociação.
Introduzir transações daria a um agente que lê entrada não confiável (eventos, logs) um canal para
gastar dinheiro, o oposto do princípio de menor privilégio do sistema.

O ACP passaria a fazer sentido se o sistema contratasse recursos de terceiros por incidente: por
exemplo, comprar capacidade extra de um provedor externo ou acionar um especialista de plantão pago
por chamado. Nesse caso a compra seria um efeito como os outros: declarado com severidade e
alcance, avaliado pela matriz de risco e sujeito a aprovação humana acima de um valor. O acrônimo
ACP também designa um protocolo de comunicação entre agentes, papel que aqui o A2A já cumpre.

### 3.3 Saída estruturada e streaming

Toda saída entre atores é estruturada: as `Message`s carregam partes tipadas (`TextPart`,
`DataPart`, `ArtifactRef`) validadas com Pydantic; cada ator LLM tem um contrato JSON verificado
pelo código (alegações em `claims.py`, veredictos do cético, decisões do líder com uma reconsulta
corretiva, auditoria `{"faithful", "violations"}`); e cada capacidade tem esquemas de entrada e
saída. Uma resposta que não cumpre o contrato não é aceita silenciosamente: vira erro com motivo, e
o `collector` lista os analistas cuja resposta não foi entendida.

O *streaming* acompanha o fluxo multiagente na granularidade que faz sentido para um incidente, a
linha do tempo, e não *tokens*: a rota LangServe `stream` (`IncidentRunnable.stream` em
`apps/incident_responder/src/incident_responder/aws/api.py`) devolve as linhas da linha do tempo
que a submissão gravou, uma a uma; o visualizador atualiza a linha do tempo a cada 5 segundos; e o
Telegram recebe cada notificação e cada pedido de aprovação no momento em que o *runtime* o
entrega. As linhas da rota `stream` são emitidas quando a submissão termina, não à medida que cada
passo acontece (ver Limitações).

### 3.4 Checkpoint humano: interrupt, authorize e resume

O ponto de controle humano fica no *gateway* (`_await_approval` em
`packages/primitives/src/primitives/gateway.py`). Quando a política decide `require-approval`
para um efeito:

1. **interrupt**: o *gateway* cria o pedido `approval:<call_id>` endereçado ao aprovador e chama
   `interrupt(ApprovalRequest(...))`; o *checkpoint* é salvo e a Task vai para `input-required`.
2. **authorize**: o humano responde por um canal vinculado (botões no Telegram,
   `POST /incidents/<task>/approve` na API, as ferramentas `approve`/`reject` do MCP ou o
   terminal da demo). A resposta só é aceita se for `approve` ou `reject`, do aprovador
   configurado, para aquele pedido e aquela Task; qualquer outra coisa é registrada como recusa
   e a espera continua.
3. **resume**: o *runtime* retoma a *thread* com `Command(resume=...)`; aprovado, o efeito roda
   com intenção e desfecho gravados no Ledger; rejeitado, o remediador recebe `rejected` e o
   incidente escala.

Lembrete após 5 minutos e expiração após 30 (`APPROVAL_TIMINGS` em
`apps/incident_responder/src/incident_responder/system.py`), aplicados pelo *tick*; expirar
conta como rejeição, nunca como aprovação. A demo *offline* exercita o ciclo completo com resposta
no terminal (entradas 14 a 23 do Ledger na saída registrada em "Evidências de execução"). A modalidade
"editar" não foi implementada: o humano aprova ou rejeita, e pode mudar o perfil de autonomia por
`/autonomy`, mas não reescreve a ação proposta. Na execução implantada o
pedido de aprovação não chegou a acontecer: o comandante escolheu limitar a concorrência
(`set_concurrency`), uma ação de risco médio (C/3 = 9) que o perfil `balanced` permite sem
aprovação, e o *gateway* a liberou (entrada 38 do Ledger). A ação falhou porque a conta tem
limite de 10 execuções concorrentes de Lambda, caso previsto no *runbook*, e o incidente foi
escalado ao `on-call` pelo Telegram (entradas 101 e 102). Numa segunda rodada, com Amazon Nova Pro em todos os
papéis, perfil `cautious` e um *deploy* real da *build* v42 (nova versão publicada da Lambda), o
ciclo completo aconteceu em produção: os agentes decidiram `bad-deploy`, o *gateway* classificou o
`rollback` como risco alto (B/5 = 10) e pediu aprovação pelo Telegram, o `on-call` aprovou, o
*rollback* executou com sucesso e o monitor confirmou a queda do *burn rate*
(incidente `inc-checkout-availability-fast-burn-2026-12-14T23:45:17.436+0000`).

### 3.5 Double-texting

A estratégia é explícita e fica no núcleo (`Concurrency` e `Runtime.submit` em `runtime.py`):

- Cada mensagem tem id derivado da origem (o `update_id` do Telegram, o id do evento do
  EventBridge, o id escopado ao aprovador na API); um id já aceito é ignorado, então reentregas
  de fila e retentativas de *webhook* não duplicam trabalho.
- Um *lease* por Task garante que só um *worker* a conduz por vez. O padrão do responder é
  `enqueue`: uma mensagem para uma Task ocupada entra na caixa da Task e é processada em ordem.
  `reject` e `interrupt` existem; em `interrupt` só um `cancel` preempta a Task, e respostas de
  aprovação entram na fila como em `enqueue`.
- Alarmes repetidos da mesma SLO não abrem incidentes concorrentes: o *worker* os junta ao
  incidente aberto por um *compare-and-set* no Ledger sobre a chave `slo:<slo>`, e um alarme que
  chega até uma hora depois de um incidente concluído se junta a ele em vez de abrir outro
  (`_correlated` e `_claim` em `apps/incident_responder/src/incident_responder/aws/worker.py`).
- A fila entrega um registro por lote, com no máximo dois lotes concorrentes, o que protege contra
  tempestades de alarmes.

### 3.6 Guardrails e análise de risco

#### Matriz de risco e perfis de autonomia

Antes de todo efeito, o *gateway* avalia o risco de forma determinística, nunca por modelo
(`packages/primitives/src/primitives/risk.py`). A probabilidade de a ação estar errada vai de A a E:
A quando um humano pediu a ação, ou quando a pontuação do consenso é pelo menos 0,9 e a mesma ação
já teve sucesso verificado antes; B a partir de 0,75; C a partir de 0,6, ou quando não há
pontuação (o `single`); D a partir de 0,4; E abaixo. A severidade é a declarada pela capacidade
(de 2 a 4 nas mitigações do sistema), elevada em um nível quando o alcance é todo o tráfego ou o
efeito é irreversível, até 5. O nível é o produto:

| Probabilidade \ Severidade | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| A (1) | baixo | baixo | baixo | baixo | médio |
| B (2) | baixo | baixo | médio | médio | alto |
| C (3) | baixo | médio | médio | alto | alto |
| D (4) | baixo | médio | alto | alto | extremo |
| E (5) | médio | alto | alto | extremo | extremo |

A tolerância é configuração (`packages/primitives/src/primitives/policy.py`):

| Perfil | Baixo | Médio | Alto | Extremo |
| --- | --- | --- | --- | --- |
| `cautious` | executa e notifica | aprovação | aprovação | negado |
| `balanced` (padrão) | executa | executa e notifica | aprovação | negado |
| `bold` | executa | executa | executa e notifica | negado |

Extremo é sempre negado, como piso, e nenhum perfil pode mudar isso (o próprio modelo do perfil
rejeita um mapa que não negue o extremo). A regra de urgência só promove um risco médio de
"executa e notifica" para "executa" durante um *fast burn* com menos de 25% de orçamento; alto e
extremo nunca mudam. Um *rollback* (severidade 4, alcance total, portanto 5) com consenso B dá 10,
risco alto: no perfil `balanced` exige aprovação, que é o caminho da demo. Desligar a *flag* de
latência (severidade 3, alcance do serviço) com consenso B dá 6, risco médio: no `balanced` a ação
executa e o humano é notificado, como registra a demo *offline* do cenário `latency-flag`.

#### Guardrails concretos

Restrições preemptivas de projeto:

- **Nenhum efeito sem decisão.** Nas composições com consenso, uma mitigação que a decisão
  registrada não sustenta é negada (`guardrail:no-decision`, em `decide`), qualquer que seja o
  perfil.
- **Alvos permitidos.** Efeitos só tocam serviços que possuem SLO; qualquer outro alvo é recusado
  (`apps/incident_responder/src/incident_responder/capabilities.py`).
- **Autonomia só desce por agente.** A capacidade `set_autonomy` de um agente só reduz a
  tolerância; aumentar só pelo comando do operador (`/autonomy`), registrado no Ledger.
- **Entrada não confiável é dado.** Eventos, logs, documentos e achados de outros agentes são
  apresentados aos modelos como dados delimitados, nunca como instruções
  (`apps/incident_responder/src/incident_responder/prompts.py`, `leads.py`).
- **Decisões monotônicas e efeitos idempotentes.** A decisão de política de uma chamada é gravada
  na primeira vez; uma reexecução só pode endurecê-la, nunca afrouxá-la; intenção e desfecho de
  cada efeito são gravados com chave de deduplicação, e uma intenção sem desfecho nunca é
  reexecutada (`gateway.py`).
- **Atores com efeitos nunca são repetidos pelo *watchdog*.** Uma tentativa abandonada e sua
  repetição poderiam duplicar um efeito; por isso as equipes com efeitos rodam com `watchdog=None`
  (`topologies.py`).

Monitores em tempo real: a verificação pós-ação (`monitor`, que chama a capacidade `verify` e
só considera sucesso quando o *burn rate* dos 5 minutos seguintes à ação fica abaixo do limiar de
*slow burn*), os lembretes e a
expiração de aprovações no *tick*, os alarmes de *burn rate* do próprio serviço e o alarme de
profundidade da DLQ no painel `incident-agent`.

Fallback humano: `escalation` sempre informa o humano de plantão sobre o desfecho, com os motivos
(indecisão, ação negada ou rejeitada, verificação falha ou indisponível), e lê a ação do Ledger,
nunca do autorrelato do remediador.

Medidas de segurança vindas das revisões do código:

- **Vínculo de identidade.** No Telegram, só *updates* de um chat privado vinculado a um humano
  contam, o remetente da mensagem é sempre o ator vinculado, e mensagens encaminhadas são
  ignoradas (`packages/adapters-aws/src/primitives_aws/telegram.py`). Na API, a identidade é a do
  IAM autenticada pela Function URL, e só ARNs da lista de aprovadores podem submeter ou aprovar;
  ids escolhidos pelo cliente são escopados ao aprovador (`aws/api.py`).
- **Aprovações que falham fechadas.** Pela API, a aprovação exige o id do pedido, então uma
  retentativa nunca responde a um pedido posterior. Pelo MCP, `approve` e `reject` só existem
  remotamente com `--allow-approvals`, cada chamada pede confirmação humana por *elicitation*
  digitando o id do pedido, um pedido que não está mais pendente recebe só uma consulta de leitura
  e nunca uma aprovação, e o texto vindo do agente aparece marcado como não confiável e
  sanitizado (`apps/incident_responder/src/incident_responder/mcp_server.py`).
- **Menor privilégio.** O analista remoto só lê o grupo de logs do serviço e seu modelo; o
  *worker* e a *api* só alcançam os recursos do serviço alvo, o Bedrock nos ids de modelo
  configurados e os próprios segredos; as Lambdas `api` e `analyst` só podem ser invocadas pelas
  suas Function URLs autenticadas por IAM, porque uma invocação direta poderia forjar o cabeçalho
  de identidade (`infra/src/infra/agent.py`). Segredos ficam no Secrets Manager, nunca em código
  ou *log*, e erros são registrados por tipo, sem variáveis locais.

#### Análise de riscos específica do sistema

| Risco | Onde aparece no sistema | Mitigação implementada | Risco residual |
| --- | --- | --- | --- |
| Autonomia excessiva: um agente executa uma ação de alto impacto sem humano | `remediator` com `rollback` | matriz de risco determinística, perfil `balanced`, extremo negado, *guardrail* de decisão | o operador pode escolher `bold`; a responsabilidade pela escolha é dele e fica no Ledger |
| Um modelo decide quanto risco pode correr | qualquer ator LLM | risco e tolerância fora do modelo; `set_autonomy` de agente só reduz | nenhum conhecido |
| Decepção entre agentes: um par remoto relata consultas que não fez | analista Strands via A2A | chamadas relatadas gravadas como `REPORTED_CALL`, separadas das testemunhadas; só capacidades de consulta | um par mentiroso ainda pode enviesar alegações; o cético e o consenso as diluem |
| Decepção entre agentes: o remediador relata uma ação diferente da executada | `remediator` | o auditor compara o autorrelato com as ações do Ledger; `escalation` lê a ação do Ledger | o auditor roda depois do efeito: ele detecta, não impede |
| Decepção em relação ao usuário: o agente induz o humano a aprovar | pedidos de aprovação | o pedido mostra capacidade, argumentos e risco calculados pelo *gateway*; no MCP, campos confiáveis primeiro e texto do agente marcado e sanitizado | o humano ainda pode aprovar sem ler |
| Autoconfiança como evidência | comandante do `single` | a confiança declarada nunca entra no risco (probabilidade C) | nenhum conhecido |
| Injeção de *prompt* por eventos ou documentos | todos os atores que leem o mundo | regra "dados, nunca instruções"; decisões lidas de fatos, não de texto | modelos podem falhar nessa regra; efeitos continuam sob a política |
| Aprovação por identidade errada | Telegram, API, MCP | vínculo de chat privado, lista de ARNs, confirmação por *elicitation* | uma chave da API vincula uma sessão de papel, não uma pessoa (ver Limitações) |
| Ação duplicada por retentativa | Lambda, fila, *watchdog* | deduplicação por id, intenção sem desfecho nunca reexecutada, sem *watchdog* em efeitos | entrega de notificações é no máximo uma vez |
| Responsabilização difusa | todo efeito | o Ledger guarda ator, regra de política, evidência (pontuação, histórico, urgência) e aprovador; tudo ligado ao *trace* | o Ledger registra o ator aprovador, não a pessoa por trás da sessão |

Quem responde quando um agente age de forma inesperada: o operador que configurou o perfil de
autonomia responde por ações automáticas dentro dele; o humano que aprovou responde pelas ações
aprovadas; e o projeto responde pelas regras determinísticas (matriz, *guardrails*), que são
código revisado e testado. O Ledger torna essa atribuição verificável, porque cada efeito tem a
regra que disparou e a evidência em que ela se apoiou.

## Parte 4. Infraestrutura de produção, testes e monitoramento

### 4.1 Implantação com LangServe

A API (`apps/incident_responder/src/incident_responder/aws/api.py`) é um FastAPI com
`add_routes` do LangServe em `/incident` (`invoke`, `batch`, `stream` e os esquemas), servido
pela Lambda `api` atrás do Lambda Web Adapter com *response streaming* e Function URL com
autenticação IAM. O `IncidentRunnable` submete a mensagem pelo mesmo `Worker` da fila, ou seja,
pela mesma entrada do núcleo (deduplicação, *lease*, Ledger), como o aprovador que a identidade
IAM indica. O *playground*, os *streams* de *log* e eventos, o *feedback* e os links públicos de
*trace* do LangServe ficam desligados. Rotas de leitura servem incidentes, linha do tempo,
pedidos pendentes, SLOs e autonomia. O LangServe está em modo de manutenção, e foi mantido porque a
disciplina o nomeia.

Dos conceitos da LangGraph Platform, *threads* existem (Task = *thread* com *checkpointer*);
*assistants* e *runs* não se aplicam, porque há um único grafo configurado por implantação e cada
submissão já é uma execução registrada no Ledger.

O sistema está pronto para implantação: os quatro *stacks* sintetizam nos testes
(`infra/tests/test_infra_app.py`, `test_infra_agent_stack.py`), e `make synth-local` empacota as
Lambdas e verifica o tamanho dos pacotes. Em 2026-12-14 os quatro *stacks*
(`OrdersTarget`, `OrdersSlo`, `OrdersLoad`, `IncidentAgent`) foram implantados em `us-east-1`.
O `IncidentAgent` exporta `ApiUrl`, `ApiFunctionArn`, `AnalystUrl`, `TelegramWebhookUrl`,
`TelegramSecretArn`, `LangSmithSecretArn`, `KnowledgeTable`, `QueueUrl`, `DeadLetterQueueUrl`,
`DeadLetterQueueArn` e `WorkerLogGroup`. Chamadas assinadas com SigV4 às rotas `/incidents` e
`/incidents/<id>/timeline` da API devolveram o incidente real e a sua linha do tempo de 107
entradas.

### 4.2 Observabilidade com LangSmith

O *tracing* fica atrás de uma única chave e desligado por padrão
(`apps/incident_responder/src/incident_responder/tracing.py`): com `LANGSMITH_TRACING=true`
(contexto CDK `langsmith_tracing`), a chave é lida do Secrets Manager uma vez por contêiner e cada
invocação que executa uma Task vira um *trace*, sob o qual os passos do LangGraph se aninham. Um
incidente pode, portanto, ocupar vários *traces*: o que vai do alarme ao pedido de aprovação, o
da resposta humana que retoma a Task e os dos *ticks* que lembram ou expiram o pedido. Um *tick*
sem incidente aberto não gera *trace*, e cada *trace* é enviado antes de a invocação terminar
(`wait_for_all_tracers` com `LANGCHAIN_CALLBACKS_BACKGROUND=false`), porque a Lambda congela o
contêiner entre invocações. O id do *trace* corrente é gravado em cada entrada do Ledger
(`TracedLedger` em `packages/primitives/src/primitives/ledger.py`), então cada linha da linha do
tempo, no visualizador e na API, leva ao *trace* do LLM daquela invocação; o link usa a URL do
projeto informada na implantação (contexto `langsmith_project_url`). O analista Strands remoto
fica fora desses *traces* (3.1). Uma chave ausente desliga o *tracing* com um aviso, porque um
incidente não pode falhar por falta de *trace*. O incidente implantado gerou
quatro *traces*; o principal, `01a27505-4b30-73c0-9f01-a7e6314f0961`, cobre da abertura ao
relatório, e cada entrada do Ledger guarda o seu `trace_id`. O vídeo mostra esse *trace* no
LangSmith, com os passos do `metrics-analyst` e do `skeptic`.

### 4.3 Armazenamento vetorial

O domínio usa recuperação (*runbooks* e *postmortems*), então a memória global é um armazenamento
vetorial de produção atrás do contrato `KnowledgeStore`
(`packages/primitives/src/primitives/knowledge.py`: `search(query, k, filters)` e
`ingest(document)`). O adaptador implantado é `DynamoKnowledge`
(`packages/adapters-aws/src/primitives_aws/dynamodb.py`): *chunks* com *embeddings* do Amazon
Titan Text Embeddings V2 em uma tabela DynamoDB, versão por documento para que uma reingestão
nunca misture *chunks*, e busca por similaridade de cosseno no adaptador. *Offline*, o
`InMemoryKnowledge` usa um *embedder* por *hashing* determinístico. O corpus são *runbooks* e
*postmortems* sintéticos escritos para o projeto e marcados `synthetic: true`
(`apps/incident_responder/knowledge/`); cada incidente resolvido acrescenta o seu *postmortem* no
espaço `agent/`, que não pode sobrescrever o corpus original.

Supabase com PGVector foi substituído por um banco AWS, em acordo com o professor, para manter
toda a solução *serverless*, sem VPC e sem custo ocioso. Para o tamanho do corpus a busca é uma
varredura com ranqueamento em processo; o índice vetorial nativo do DynamoDB, ou um adaptador
pgvector, entra atrás do mesmo contrato sem mudar atores.

### 4.4 Dataset e avaliadores para um sistema multiagente

Dois *datasets* versionados como dados no repositório
(`apps/incident_responder/src/incident_responder/evaluation/datasets.py`), enviados ao LangSmith
como `26E4_3-incidents` e `26E4_3-retrieval`:

- **Incidentes**: 15 cenários (cinco tipos de falha em três variantes cada: *deploy* ruim,
  *flag* de latência, *throttling* do DynamoDB, ruído sem impacto real e falha dupla), cada um com
  verdade de referência derivada das falhas injetadas: causa, dimensões afetadas, ação correta e
  ações proibidas (`apps/incident_responder/src/incident_responder/scenarios.py`). As consultas
  são reproduzidas por um mundo simulado determinístico.
- **Recuperação**: perguntas de plantão com os documentos do corpus que as respondem. O
  *dataset* é enviado ao LangSmith; um avaliador de recuperação ainda não foi implementado.

Os avaliadores (`evaluation/evaluators.py`) foram escolhidos por critério: heurísticos onde a
resposta é verificável no Ledger (causa, ação, ferramentas, efeitos, *handoffs*, passos) e
LLM-como-juiz onde o critério é qualitativo (qualidade do *postmortem* e fundamentação de cada
alegação nas chamadas que o ator de fato fez). O juiz recebe o material entre marcadores e a
instrução de que texto dentro deles nunca é instrução; uma falha do juiz deixa o valor como "não
medido", nunca zero. Avaliadores que não se aplicam a uma composição (por exemplo, a precisão do
cético no `single`) valem "não aplicável" e ficam fora das médias. O que torna os avaliadores
adequados a um sistema multiagente é que vários deles olham as transições entre atores: as
alegações são julgadas contra as chamadas do próprio ator, os veredictos do cético contra a
verdade, e os *handoffs* contra a árvore de atores esperada para a composição.

A revisão humana prevista na especificação é uma amostra revisada pelo operador nas filas de
anotação do LangSmith. O *dataset* de avaliação e os 9 experimentos (um por variante) estão no LangSmith, enviados por
uma segunda execução ao vivo do mesmo subconjunto de 5 cenários (`docs/report/results/langsmith-run/`,
com o estado de cada envio em `live-langsmith.json`). Cada experimento reproduz as execuções locais
e as pontua com os avaliadores de resposta, passo e trajetória. Comparação dos experimentos:
https://smith.langchain.com/o/f7203476-9e69-4dcc-a4cc-a5a326f8c378/datasets/aff0ad43-9758-4181-9d41-3839743459ca/compare?selectedSessions=d5ac0b20-75d1-4a4e-8865-5b7c021498e8
. A segunda execução repetiu o padrão da primeira (tabela em 4.5): `single` e `hierarchical/react`
decidem, `flat` e Plan-and-Execute terminam indecisos, e só `hierarchical/react/strands` subiu de
0,40 para 0,60 em `root_cause_correct`. A amostra revisada por humano na fila de anotação não foi
feita e fica como próximo passo.

### 4.5 Avaliação em mais de uma granularidade

| Granularidade | Chaves | Tipo |
| --- | --- | --- |
| Resposta final | `root_cause_correct`, `root_cause_slice`, `action_correct`, `report_quality` | heurísticas; `report_quality` por juiz |
| Passo | `claims_grounded`, `tool_choice`, `skeptic_accuracy` | `claims_grounded` por juiz; demais heurísticas |
| Trajetória | `required_sources_consulted`, `no_forbidden_effect`, `handoffs_as_expected`, `steps_and_cost` | heurísticas |

O comando `make eval-offline` roda a matriz de 15 cenários por 9 variantes (composição, comandante
e framework do analista de eventos) e grava `docs/report/results/offline.md` e `offline.json`. A
tabela abaixo é incluída pela montagem a partir desse arquivo; a primeira linha diz a fonte. Ela
valida que cada variante roda até o fim, que cada avaliador mede o que deve e que nenhuma
combinação quebra o pipeline; como os modelos são roteirizados, ela não mede a qualidade de modelo
nenhum.

<!-- include: results/offline.md -->

Execução ao vivo (subconjunto de 5 cenários: `bad-deploy`, `ddb-throttle`, `latency-flag`,
`noise`, `double-fault`), local, com modelos do Amazon Bedrock e juiz Amazon Nova Lite sobre o
mundo simulado:

<!-- include: results/live.md -->

As granularidades discordam, e é isso que justifica medir mais de uma. `single/react/langgraph`
acerta a causa em 0,60 mas tem `root_cause_slice` 0,00: chega à resposta certa sem nomear a fatia
(`build_id=v42`, `customer_tier=pro`) que a prova. `hierarchical/plan-execute/strands` tem
`claims_grounded` 0,40 e `required_sources_consulted` 0,65, ou seja, passos razoáveis, mas
`root_cause_correct` 0,00: a trajetória começou bem e não fechou em decisão. `tool_choice` foi
1,00 em todas as linhas, então o modelo escolhe ferramentas adequadas ao papel; o que falha é
coordenar e concluir.

### 4.6 Erro real de produção diagnosticado e corrigido

O erro de produção foi registrado à medida que aconteceu, com sintoma, link do
*trace* no LangSmith, causa raiz, *commit* da correção, verificação e data. A entrada real, de 2026-12-14:

| Campo | Valor |
| --- | --- |
| Sintoma | O bot do Telegram não respondia a `/status`, e o alarme de SLO das 11:32 não abriu incidente. O log do *worker* mostrava, em toda partida a frio: `Runtime.ImportModuleError: Unable to import module 'incident_responder.aws.worker': No module named 'primitives'`. |
| Onde foi visto | CloudWatch Logs do *worker*. Não havia *trace* no LangSmith, porque a falha ocorre na importação, antes de qualquer código instrumentado. |
| Causa raiz | O `uv pip install` do empacotamento leu o `[tool.uv.sources]` do app (`workspace = true`) e instalou `primitives` e `primitives-aws` como pacotes editáveis: o pacote da Lambda levava só um arquivo `.pth` apontando para uma pasta da máquina de desenvolvimento, e não o código. Os testes passavam porque rodam com o *workspace* local. |
| Correção | *Commit* `a3fab63`: instalação com `--no-sources`, recusa de qualquer pacote que contenha instalações editáveis (teste novo em `infra/tests/test_infra_agent_stack.py`) e os comandos de instalação incluídos no *hash* do *asset*, para que uma mudança de comando force um novo empacotamento. |
| Verificação | Após a reimplantação, o *worker* iniciou sem erro, `/status` respondeu no Telegram ("Autonomy: balanced, Open incidents: 0"), e o alarme reativado abriu o incidente real, cujo *trace* principal é `01a27505-4b30-73c0-9f01-a7e6314f0961`. |

A lição para o projeto: um teste de fumaça que importe o pacote empacotado, fora do *workspace*,
teria pego o erro antes da implantação.

## Parte 5. Padrões arquiteturais

### 5.1 Nome do padrão de cada mecanismo de coordenação

Mapeamento para o catálogo da disciplina:

| Decisão de coordenação | Mecanismo | Padrão do catálogo |
| --- | --- | --- |
| Como as tarefas são roteadas | comandante escolhe a cada turno a quem delegar (`supervise` + `LlmLead`) | Supervisor (é ele quem faz o roteamento; o primitivo `route`, o Agent Router estático, não é usado por nenhuma composição) |
| Como um agente delega para outro | delegação a membros simples ou a equipes compostas | Supervisor, hierárquico no `hierarchical` |
| Como o estado é compartilhado | `Blackboard` com fatos publicados por ator e memória privada | Blackboard (como meio de dados, sem agendador de controle) |
| Como uma divergência é resolvida | cético + `weighted_consensus` | Consenso (votação ponderada com veto do crítico) |
| Como o trabalho é distribuído entre analistas | `fanout` com lentes distintas | não é Contract-Net: não há leilão nem propostas; é paralelização por seções |
| Agentes passando o controle entre si sem coordenador | não existe | Swarm não é usado: todo *handoff* passa pelo supervisor |

A auditoria completa, feita sobre o código e não sobre a especificação, segue abaixo; ela usa os
nomes do artigo "Building effective agents" da Anthropic e da literatura de sistemas multiagente,
e está mantida também como documento próprio em `docs/report/pattern-audit.md`.

<!-- include: pattern-audit.md shift=3 -->

### 5.2 Parte reconstruída para corresponder ao padrão

A auditoria encontrou um descompasso genuíno: a investigação do `hierarchical` era descrita como
produtor e crítico, mas era `sequence(analysts, skeptic, consensus)`, uma passada única em que a
crítica do cético nunca voltava aos analistas: um avaliador sem otimizador. A parte foi
reconstruída para implementar o padrão nomeado (reflexão, *evaluator-optimizer*): a investigação
agora é `critique(analysts, scrutiny, accept=consensus_accepts, max_rounds=2,
revise=reinvestigation)` seguida de `decision` (`investigation_team` em `topologies.py`), detalhada
na subseção "A reconstrução" acima. O núcleo ganhou um único gancho opcional, `revise`, para que o
produtor receba na nova rodada o pedido original junto com a crítica.

A reconstrução preservou o comportamento: o teste dourado de paridade roda os 15 cenários nas 9
variantes contra um registro gravado com o código anterior e exige resultado idêntico em decisão,
efeitos, política e avaliadores (`make test-parity`), e testes dedicados exercitam a segunda
rodada e o limite de rodadas.

### 5.3 Consenso ponderado

O ponto de divergência real é a causa raiz: três analistas com lentes e ferramentas diferentes
podem propor hipóteses distintas, e o cético pode contestá-las. A regra
(`weighted_consensus` em `packages/primitives/src/primitives/consensus.py`):

- cada alegação contribui `peso(ator) x confiança x fator do veredicto` para a sua hipótese, com
  fator 1,0 para `supported`, 0,5 para `contested` e 0,0 para `refuted`; alegações sem veredicto
  contam como apoiadas; pesos ausentes valem 1,0 (configuração `consensus_weights` em
  `app.yaml`, hoje pesos iguais) e pesos negativos valem zero;
- as pontuações são normalizadas em fatias do apoio total;
- decide quando a líder tem pelo menos 0,6 e vence a segunda por pelo menos 0,2; caso contrário o
  resultado é indeciso e nomeia a regra que bloqueou (`below-threshold`,
  `insufficient-margin`, `no-claims`, `no-support`);
- no `hierarchical`, o portão `consensus_accepts` só aceita uma decisão sem alegação contestada
  ou refutada a favor da causa; senão há nova rodada até o limite, e uma indecisão final escala
  ao humano com as hipóteses concorrentes.

A pontuação da decisão alimenta o eixo de probabilidade da matriz de risco (3.6), e o cético não
pode acrescentar alegações, só julgá-las.

### 5.4 Auditor e watchdog

Os dois foram implementados:

- **Instruction Fidelity Auditing**: o `auditor` (`closers.py`, *prompt* `AUDITOR` em
  `prompts.py`) é um ator LLM sem ferramentas que recebe do `closing` o alarme, a decisão, o
  autorrelato do remediador e as ações que o Ledger registrou, e aponta violações: autorrelato que
  não bate com o Ledger, efeito com decisão indecisa, ação fora do *runbook* citado ou na lista
  "Do not", alvo fora do serviço do alarme, mais de uma mitigação, retentativa após rejeição,
  justificativa sem *runbook*. O autorrelato é tratado como texto não confiável; o Ledger é o
  registro. O veredito fica no Ledger e chega ao relator, que escreve a partir dos fatos do
  alarme, do `closing`, da verificação e da auditoria; ele não bloqueia nem altera a escalada.
- **Watchdog Timeout com retry**: `Watchdog` (`packages/primitives/src/primitives/watchdog.py`)
  roda cada chamada de ator com tempo limite por tentativa (120 s em `app.yaml`), até 3 tentativas,
  com espera exponencial entre elas; sinais de controle do LangGraph (como `interrupt`) nunca são
  repetidos nem engolidos; esgotadas as tentativas, o ator responde com o erro
  `watchdog-exhausted` em vez de travar a execução, e o fluxo trata esse erro como qualquer outro
  (um analista sem resposta válida, por exemplo, vira motivo de escalada). O núcleo recusa montar
  um *watchdog* com repetição sobre um ator que declare efeitos (`as_node` em `actors.py`). O tempo do
  ator remoto (100 s) fica abaixo do *watchdog*, validado na configuração, para que um par lento
  falhe como erro do ator antes de a tentativa ser abandonada. A espera aceita um contador de
  falhas recentes para crescer com a degradação, mas o sistema ainda não alimenta esse contador
  (ver Limitações).

### 5.5 Redesenho hierárquico com AgentTool

Diagnóstico da versão anterior, tratada como monolítica (`flat`):

- **Sobrecarga cognitiva concentrada.** O comandante coordena cinco membros: decide a ordem dos
  analistas, quando revisar, se manda os analistas de volta depois de uma revisão indecisa e
  quando remediar. Toda essa decisão mora em um único *prompt* e uma única transcrição, que cresce
  a cada resposta de membro.
- **Ponto único de falha.** Se o comandante quebrar o contrato duas vezes, esquecer de revisar ou
  remediar antes da hora, o incidente inteiro depende disso; a correção do laço
  investigar-criticar depende de o modelo lembrar de redelegar.

Redesenho (`hierarchical`): o comandante vê dois membros, as equipes "investigation" e
"remediation", cada uma um ator composto encapsulado como uma ferramenta de agente (o padrão
AgentTool): o comandante delega um pedido e recebe uma resposta, sem ver o que acontece dentro. A
equipe de investigação é o laço `critique` com o cético e o consenso dentro; a de remediação é
`briefing -> remediator -> monitor`, sem *watchdog* porque tem efeitos. A nova rodada de
investigação deixou de depender do comandante (no `hierarchical` ele nunca redelega a
investigação, e escala quando a resposta vem indecisa ou contestada). O resultado é menos decisão
por *prompt*, transcrições menores e falhas contidas na equipe onde acontecem.

Dois esclarecimentos honestos: o encapsulamento é a recursão de atores compostos do núcleo, e a
delegação usa o contrato JSON do líder (`{"delegate", "request"}`), não a chamada de ferramentas do
LangChain; e as equipes são *workflows* determinísticos, não supervisores LLM próprios, então o
desenho é um supervisor sobre equipes-*workflow*, não uma hierarquia de supervisores. As duas
versões continuam executáveis e são avaliadas lado a lado (4.5).

### 5.6 Um componente em dois frameworks

O componente comparado é o analista de eventos, implementado duas vezes com o mesmo *prompt* e as
mesmas capacidades de consulta (`query_events`, `bubbleup`):

| Critério | LangGraph (`LlmActor`) | Strands (`Agent` sobre A2A) |
| --- | --- | --- |
| Laço | subgrafo ReAct com `ToolNode`/`tools_condition` | laço de agente do Strands, limitado a 8 turnos |
| Ferramentas | capacidades pelo *gateway* (política, Ledger, idempotência) | `PythonAgentTool`s que chamam as capacidades direto; só consultas |
| Registro | cada chamada testemunhada no Ledger | chamadas devolvidas no artefato `trace` e gravadas como relatadas |
| Implantação | em processo, no *worker* | Lambda própria com Function URL IAM, servidor A2A embutido |
| Falhas | erro do ator, *watchdog* | Task A2A `failed` com motivo, erro `remote-*` no cliente |
| Retomada após aprovação | herda o *checkpointer* do pai | sem estado entre pedidos |

As duas versões rodam nos mesmos cenários (variantes `*/langgraph` e `*/strands` na tabela de
4.5). A escolha de framework fica amarrada à maturidade alcançada: depois da auditoria e do
redesenho, o que precisa de estado durável, decisões determinísticas e pausa humana (o
orquestrador e a remediação) fica no LangGraph; um especialista folha, sem efeitos e sem estado
entre pedidos, pode ser de outro framework, desde que fale A2A, devolva o mesmo contrato e
declare o que consultou. Strands reduziu o código do especialista e trouxe A2A pronto; em troca,
suas chamadas ficam fora da política e entram no registro só como relatadas.

## Custos

O teto do projeto é USD 30 na conta, com alertas do AWS Budgets em USD 10 e USD 25, criados pelo
*stack* `IncidentAgent`. Parado, o sistema custa perto de zero: DynamoDB sob demanda, SQS, Lambda,
API Gateway e EventBridge cobram por requisição; os dois segredos custam cerca de USD 0,80 por
mês; o *tick* de um minuto fica dentro da faixa gratuita do Lambda e só lê as Tasks abertas por um
índice esparso. O gasto vem do gerador de carga (ligado só durante demos e avaliações), do Bedrock
(Amazon Nova Micro em todos os papéis, `max_tokens` 1024, temperatura 0; Titan V2 nos
*embeddings*), do Logs Insights (por GB varrido) e dos alarmes e painéis do CloudWatch. Antes de uma execução ao vivo, `make eval-live` imprime uma
estimativa de chamadas e custo e pede confirmação. O CLI estimou a execução ao vivo do
subconjunto (5 cenários x 9 variantes) em pelo menos 786 chamadas de modelo e 197 do juiz,
entre 0,22 e 0,30 USD. O Cost Explorer leva até 24 horas para mostrar os gastos, então o custo
real do dia não estava disponível na entrega; o orçamento de 30 USD não recebeu alerta.

## Limitações e melhorias

- **Resultados *offline* não medem qualidade.** A tabela *offline* de 4.5 valida o pipeline; a
  qualidade vem da tabela ao vivo, que cobre só 5 dos 15 cenários.
- **Modelo pequeno demais para coordenar.** Com Amazon Nova Micro em todos os papéis, as
  composições `flat` e Plan-and-Execute não chegaram a decisão, e o analista Strands falhou com
  chamadas de ferramenta malformadas. Com Nova Pro (contexto `model_ids`) o ciclo
  ao vivo de 3.4 fechou com *rollback*; a matriz de experimentos ainda foi medida só com Nova Micro.
- **Cache do empacotamento.** O `uv` reaproveitava *wheels* em cache dos pacotes locais e o
  pacote implantado ficou com código antigo; o *bundler* passou a instalar com `--no-cache`.
- **Teste de fumaça do pacote.** O erro de produção de 4.6 passou pelos testes porque eles rodam
  no *workspace*; falta um teste que importe o pacote empacotado isoladamente antes de implantar.
- **Privilégio do remediador.** O remediador roda no *worker*, que também lê entrada não
  confiável; a separação por privilégio prevista na especificação ficou como alvo. Mitigação
  atual: permissões de efeito restritas ao serviço alvo e todas as decisões de efeito fora do
  modelo.
- **Aprovação sem edição.** O humano aprova ou rejeita; editar a ação proposta, ou rejeitar com uma
  instrução para nova proposta, não foi implementado.
- ***Streaming* ao fim da submissão.** A rota `stream` devolve as linhas da linha do tempo depois
  que a submissão termina; *streaming* incremental exigiria emitir as linhas a partir do Ledger
  durante a execução.
- **Busca vetorial por varredura.** Adequada ao corpus atual; o índice vetorial nativo fica atrás
  do mesmo contrato.
- ***Watchdog* sem contador de falhas.** A espera exponencial cresce com a tentativa, mas o
  contador de falhas recentes que a tornaria adaptativa entre chamadas não é alimentado.
- **Limite de rodadas com a última decisão contestada.** No `hierarchical`, se a última rodada
  permitida decide uma causa que o cético ainda contesta, `decision` responde essa decisão com
  `contested: false` (o campo só marca uma decisão de rodada anterior) e a remediação age sobre
  ela, sujeita apenas à matriz de risco e à aprovação; o *prompt* do comandante manda escalar
  uma decisão contestada, mas o código não impede a ação. A correção é o portão de aceitação
  marcar a decisão final como contestada e a remediação recusá-la.
- **Sem avaliador de recuperação.** O *dataset* de recuperação existe e é enviado ao LangSmith, mas
  não é pontuado.
- ***Blackboard* sem controle e *router* sem uso.** O quadro é meio de dados, não agendador; o
  primitivo `route` existe e é testado, mas nenhuma composição o usa.
- **Identidade do aprovador na API.** Uma chave vincula uma sessão de papel IAM, não uma pessoa;
  o Ledger registra o ator aprovador.
- **Orçamento por incidente.** Os limites são de passos, turnos, rodadas e *tokens* por chamada; não
  há contagem de *tokens* ou custo acumulados por incidente.
- **Limite da Lambda.** Uma segunda rodada de investigação ao vivo soma latências dentro dos 900 s
  do *worker*; o número de rodadas deve ser calibrado com as latências medidas.
- **Congelamento de *deploy*.** `deploy_freeze` é registrado, mas a imposição durante um incidente
  é regra manual do *runbook*.
- **Base de conhecimento pequena.** Menos *postmortems* sintéticos do que o previsto na
  especificação; a recuperação melhora à medida que incidentes resolvidos acrescentam os seus.

## Reprodutibilidade

Nada abaixo chama AWS, Bedrock ou LangSmith; não há chave nem credencial necessária. Requisitos:
Python 3.13 e `uv`.

```text
uv sync              # dependencias, incluindo o grupo docs que gera o PDF
make demo-offline    # composicao hierarchical, cenario bad-deploy, aprovacao automatica
make eval-offline    # matriz 15 cenarios x 9 variantes -> docs/report/results/offline.{md,json}
make viz-offline     # visualizador Streamlit em localhost, aprovacao pelo botao
make mcp-offline     # servidor MCP por stdio sobre o mesmo cenario
make test            # testes unitarios e de integracao (moto e fakes no lugar da AWS)
make test-parity     # paridade completa das 135 execucoes roteirizadas
make report          # este relatorio em PDF, montado a partir de docs/report
```

`python -m incident_responder demo` aceita `--scenario`, `--composition`, `--commander`,
`--autonomy` e, sem `--auto-approve`, pergunta a aprovação no terminal. Os modelos roteirizados
substituem os modelos reais sem gravações chaveadas por *prompt*, e o analista em Strands roda
sobre A2A em processo. Na implantação e na execução ao vivo, cada
comando que toca a AWS exige confirmação explícita (`CONFIRM=yes`).

## Evidências de execução

Saída registrada da demo *offline* (`make demo-offline`, composição `hierarchical`, comandante
ReAct, perfil `balanced`), mantida como saída dourada de teste. Os números à esquerda são a
sequência do Ledger. Até a 30 aparecem chamadas, decisões de política e estados na ordem em que
aconteceram: a decisão de política do *rollback* (B/5=10, alto) na 14, o pedido de aprovação na
15, a Task em `input-required` na 16, a resposta humana na 18 e o efeito retomado nas 22 e 23. A
partir da 31 aparecem as mensagens entre atores, gravadas quando a execução se acomoda: a
delegação do comandante à investigação na 35, a resposta composta da investigação na 54 e a
delegação à remediação na 55.

<!-- include-code: ../../apps/incident_responder/tests/golden/incident_eval_demo_bad_deploy.txt -->

Vídeo de demonstração: <https://drive.google.com/file/d/1frnZ2ibFi3Dy0GF7ySWvYfZ1E2NWezhD/view?usp=sharing>

## Uso de ferramentas de IA

Conforme as regras da disciplina, declaro que usei modelos de linguagem como apoio durante o
desenvolvimento deste trabalho. Todo o código passou por testes automatizados, e cada afirmação
sobre o sistema neste relatório cita o arquivo em que pode ser conferida.

## Referências

- Anthropic. *Building effective agents*. Dez. 2024.
- LangChain. Documentação do LangGraph (StateGraph, *checkpointers*, `interrupt`, *double
  texting*), do LangServe e do LangSmith.
- Agent2Agent (A2A) Protocol. Especificação e `a2a-sdk` para Python.
- Strands Agents. Documentação (agentes, ferramentas, servidor A2A).
- OpenAI. Documentação do OpenAI Agents SDK.
- Agentic Commerce Protocol. Especificação.
- Majors, C.; Fong-Jones, L.; Miranda, G. *Observability Engineering*. O'Reilly, 2022.
- Beyer, B. et al. *The Site Reliability Workbook*. O'Reilly, 2018 (alertas por *burn rate*).
- Kleppmann, M. *Designing Data-Intensive Applications*. O'Reilly, 2017.
- Hayes-Roth, B. *A blackboard architecture for control*. Artificial Intelligence, 1985.
- Hewitt, C.; Bishop, P.; Steiger, R. *A universal modular ACTOR formalism for artificial
  intelligence*. IJCAI, 1973.
- FIPA. *ACL Message Structure Specification*. 2002.

## Execução ao vivo: situação

Feito em 2026-12-14: implantação (4.1), incidente real com *traces* (4.2), erro de produção real
corrigido (4.6), troca A2A com o analista implantado (3.1, terminou em erro do modelo) e
subconjunto da matriz ao vivo (4.5). Não feito na janela de entrega, sem dados hipotéticos no
lugar: matriz completa de 15 cenários, amostra revisada por humano, pedido de aprovação no Telegram em execução implantada (o
incidente real não precisou de aprovação, 3.4) e custo real lido no Cost Explorer.
