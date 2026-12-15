# Auditoria de padrões de coordenação

Esta auditoria lista cada mecanismo de coordenação do sistema, o padrão da literatura que ele
implementa, onde ele está no código, a divergência encontrada entre o nome e o comportamento
real e o que foi reconstruído. Os nomes de padrões seguem o artigo da Anthropic "Building
effective agents" (dez. 2024: *augmented LLM*, *prompt chaining*, *routing*, *parallelization*
nas variantes *sectioning* e *voting*, *orchestrator-workers*, *evaluator-optimizer* e agente
autônomo) e a literatura de sistemas multiagente (supervisor, equipes hierárquicas,
*blackboard*, debate, *plan-and-execute*, *human-in-the-loop*).

A auditoria foi feita sobre o código, não sobre a especificação: quando os dois divergiam,
vale o que o código faz.

## Tabela de auditoria

| Mecanismo | Padrão | Onde no código | Divergência encontrada | O que foi feito |
| --- | --- | --- | --- | --- |
| `sequence` | *Prompt chaining* (pipeline), com portão programático quando um passo determinístico decide se segue | `packages/primitives/src/primitives/composition.py` (`sequence`); usos: raiz `incident`, `remediation`/`fix`, `review`, `report`, `investigation` (sequência do loop `deliberation` e de `decision`) e `scrutiny` (crítico de `deliberation`: cético e consenso) em `apps/incident_responder/src/incident_responder/topologies.py` | Nenhuma no primitivo. A raiz `incident` é um *chain* de passos majoritariamente determinísticos (intake, closing, escalation), não de chamadas de LLM; o nome "prompt chaining" só se aplica estritamente a `remediation` (briefing → remediator → monitor), em que o monitor é o portão programático que verifica o efeito no Ledger. | Nada. |
| `route` | *Routing* | `composition.py` (`route`) | O primitivo existe e é testado, mas **nenhuma topologia do responder o usa**. O roteamento real é dinâmico e feito por LLM: o comandante escolhe a cada turno a quem delegar (`supervise`). | Nada; registrado aqui para que o relatório não afirme uso de *routing* estático. |
| `fanout` | *Parallelization* — *sectioning* (cada analista tem uma lente e capacidades próprias: métricas, mudanças, eventos) | `composition.py` (`fanout`); `investigation_team` em `topologies.py` (`analysts`) | O fanout é *sectioning*, não *voting*: os analistas não respondem à mesma pergunta com as mesmas ferramentas. O agregado só vira votação no `consensus`, que pondera alegações sobre a mesma causa canônica. | Nada. |
| `collector` | Junção (*join*/agregador) do fanout | `apps/incident_responder/src/incident_responder/deterministic.py` (`collector`) | No `flat` ele não recebe o join do fanout e lê os fatos `<analista>.claims` do *blackboard*; o comportamento já estava documentado. | Nada. |
| `critique` | *Evaluator-optimizer* | `composition.py` (`critique`); usado em `investigation_team` (`deliberation`) | **Na versão auditada o primitivo não era usado em lugar nenhum.** A investigação hierárquica, descrita como produtor + crítico, era `sequence(analysts, skeptic, consensus)`: uma passada única, em que a crítica do cético nunca voltava aos analistas, ou seja, um avaliador sem otimizador. | **Reconstruído** (ver seção abaixo): a investigação é `critique(analysts, scrutiny, accept=consensus_accepts, max_rounds=2, revise=reinvestigation)`. O primitivo tem o gancho opcional `revise`, com o qual o produtor recebe na nova rodada o pedido original junto com a crítica. |
| Cético (`skeptic`) | Crítico/avaliador (papel de *evaluator* no *evaluator-optimizer*; verificação adversarial no espírito do debate multiagente) | `apps/incident_responder/src/incident_responder/specialists.py` (`skeptic`) | Só emite veredictos por índice (`supported`, `contested`, `refuted`); não pode acrescentar alegações (regra de projeto, garantida pelo `consensus`, que ignora alegações na resposta do cético). Não há debate em turnos entre agentes: o cético não conversa com os analistas, só os julga. Chamar isso de "debate" seria impreciso. | É o crítico do loop, com efeito real: um desafio à causa líder provoca nova rodada dos analistas. |
| `consensus` | *Voting* ponderado (*parallelization — voting*), com veto do crítico (fator 0 para `refuted`, 0,5 para `contested`) | `packages/primitives/src/primitives/consensus.py` (`weighted_consensus`); ator em `deterministic.py` (`consensus`) | Na versão auditada era só o último passo de um pipeline, sem papel de controle. | É o cálculo do portão de aceitação: `scrutiny = sequence(skeptic, consensus)` é o crítico do loop, e `consensus_accepts` lê a decisão dele (sem pontuar de novo). O `consensus` publica `challenges`, as alegações contestadas ou refutadas. |
| `supervise` + `LlmLead` (comandante `react`) | *Orchestrator-workers* / supervisor (LangGraph supervisor): um LLM decide a cada turno qual membro chamar | `composition.py` (`supervise`); `packages/primitives/src/primitives/leads.py` (`LlmLead`); `_core` e `_lead` em `topologies.py` | No `hierarchical`, as "equipes" (`investigation`, `remediation`) não têm supervisores LLM próprios: são *workflows* determinísticos (subgrafos `critique`/`sequence`). Portanto é um supervisor sobre subgrafos de *workflow*, não uma hierarquia de supervisores no sentido das "hierarchical agent teams" do LangGraph. | Nada no código; o relatório deve usar "supervisor sobre equipes-workflow", não "hierarquia de supervisores". |
| `supervise` + `PlanExecuteLead` (comandante `plan-execute`) | *Plan-and-execute* (planejar uma vez, executar por rotina, replanejar em erro) | `leads.py` (`PlanExecuteLead`) | Nenhuma: o plano é executado sem chamadas ao modelo, com no máximo `MAX_REPLANS` replanejamentos. | Nada. |
| Composição `flat` | *Orchestrator-workers*; o loop avaliador-otimizador pertence ao comandante | `_core` em `topologies.py` (`members = [*analysts, review, fix]`) | `review = sequence(collector, skeptic, consensus)` continua sendo uma passada única. Aqui isso é deliberado: no `flat` quem decide uma nova rodada é o comandante, que pode delegar de novo aos analistas depois de um `review` indeciso (o prompt `COMMANDER` manda fazer isso). Transformar `review` em `critique` produziria um loop degenerado, porque o coletor do `flat` relê os mesmos fatos e devolveria as mesmas alegações. | Mantido; a distinção entre `flat` (loop no orquestrador) e `hierarchical` (loop no `critique`) é a diferença entre as duas composições que o experimento compara. |
| Composição `single` | Agente autônomo (*augmented LLM* em loop ReAct com ferramentas) | `_core` em `topologies.py`; `packages/primitives/src/primitives/llm.py` (`LlmActor`) | Sem consenso, a confiança do comandante só informa a auditoria e nunca entra como evidência de risco (documentado em `topologies.py`). | Nada. |
| *Blackboard* (`Blackboard`, fatos compartilhados) | Arquitetura *blackboard* (Hayes-Roth, 1985): estado compartilhado que os especialistas leem e escrevem | `packages/primitives/src/primitives/state.py` (`Blackboard`); publicação de fatos em `packages/primitives/src/primitives/actors.py` (`as_node`) | Não há agendador de *blackboard* (*control shell*) escolhendo quem age pelo estado do quadro; quem age é decidido pela composição ou pelo comandante. É um *blackboard* como meio de dados, não como mecanismo de controle. | Nada. |
| Watchdog | Supervisão de confiabilidade: *timeout* por tentativa, *retry* com *backoff* exponencial (não é um padrão de agente) | `packages/primitives/src/primitives/watchdog.py`; instalado em `apps/incident_responder/src/incident_responder/system.py` | Nenhuma. Atores com efeitos rodam em composições com `watchdog=None`, porque uma tentativa abandonada e sua repetição poderiam duplicar o efeito. | Nada. |
| Auditor | Avaliador LLM pós-execução (*LLM-as-judge* de fidelidade às instruções) | `apps/incident_responder/src/incident_responder/closers.py` (`auditor`) | Avalia, mas não otimiza nem bloqueia: roda depois que o efeito já aconteceu, compara o autorrelato do remediador com o Ledger e o veredito fica no Ledger e segue como pedido ao relator do postmortem; não altera a escalada. Não é *evaluator-optimizer*. | Nada; o relatório deve descrevê-lo como auditoria pós-execução. |
| Ator remoto A2A | Delegação a agente remoto (proxy de um especialista de outro framework, Strands, via Agent2Agent) | `packages/adapters-aws/src/primitives_aws/a2a.py` (`RemoteActor`); `RemoteFactory` e `_analysts` em `topologies.py`; servidor em `apps/incident_responder/src/incident_responder/aws/analyst_server.py` | O par remoto só pode ter capacidades de consulta; as chamadas que ele relata entram no Ledger como "relatadas", nunca como testemunhadas pelo gateway. | Nada; na reconstrução o analista remoto continua dentro do produtor do loop (`analysts`). |
| Política de *double texting* | *Double texting* do LangGraph (enqueue, reject, interrupt) | `packages/primitives/src/primitives/runtime.py` (`Concurrency`, `Runtime.submit`); junção de alarmes em `apps/incident_responder/src/incident_responder/aws/worker.py` | O runtime oferece `ENQUEUE`, `REJECT` e `INTERRUPT` (não há `rollback`); o responder usa o padrão `ENQUEUE`. Alarmes repetidos da mesma SLO não viram mensagens concorrentes: o worker os junta ao incidente aberto por um *claim* com compare-and-set no Ledger, antes do runtime. | Nada. |
| Interrupção de aprovação | *Human-in-the-loop* (LangGraph `interrupt`), acionado por política de risco | `packages/primitives/src/primitives/gateway.py` (`interrupt(ApprovalRequest(...))`); `HumanActor` em `actors.py`; lembrete e expiração em `runtime.py` (`ApprovalTimings`, `tick`) | Nenhuma: o efeito só roda depois de `approve`; expirar conta como rejeição. | Nada. |

## A reconstrução: a investigação como loop `critique`

Versão auditada, no `hierarchical`:

```
investigation = sequence(analysts[fanout + collector], skeptic, consensus)
```

O cético julgava uma única vez e o consenso decidia; se a decisão saísse indecisa, ou se o
cético contestasse a causa líder, a investigação respondia assim mesmo, e só um comandante
`react` poderia pedir outra rodada (o `plan-execute` não pede). O primitivo `critique` existia
no núcleo e não era usado.

Na versão reconstruída a nova rodada é responsabilidade do próprio loop (decisão de projeto): no
`hierarchical` o comandante nunca delega `investigation` duas vezes e escala quando a resposta
vem indecisa ou contestada. A redelegação aos analistas pelo comandante continua existindo só no
`flat`, no prompt `COMMANDER` e nos roteiros offline (que, no `hierarchical`, delegam
`investigation` uma única vez).

Versão reconstruída:

```
investigation = sequence(
    deliberation = critique(
        producer = analysts[fanout(metrics, change, events) + collector],
        critic   = scrutiny[sequence(skeptic, consensus)],
        accept   = consensus_accepts,
        max_rounds = investigation_rounds (2, config/app.yaml),
        revise   = reinvestigation,
    ),
    decision,
)
```

- **Produtor**: o fanout dos analistas com o coletor como junção. Na primeira rodada recebe o
  pedido do comandante sem alterações; numa rodada seguinte recebe, via `revise`, o pedido
  original seguido de um texto e de um objeto `{"previous", "challenges"}` que nomeiam cada
  alegação contestada ou refutada (`<analista>: <causa> <veredicto>`). Assim, os analistas
  continuam vendo o alarme e veem o que foi contestado.
- **Crítico**: `scrutiny`, o cético (só veredictos) seguido do `consensus`, que pontua as
  alegações coletadas com os veredictos e lista os `challenges`. O consenso roda uma vez por
  rodada e é a única implementação da pontuação (`weighted_consensus`).
- **Portão de aceitação**: `consensus_accepts`, função pura sobre a resposta do consenso. Aceita
  quando há causa decidida e nenhuma alegação a favor dela foi contestada ou refutada. Erro,
  indecisão ou resposta malformada nunca são aceitos; o limite de rodadas encerra o loop com a
  última decisão, mesmo que o cético ainda a conteste (ver "Limites conhecidos").
- **Resposta**: `decision` lê os fatos `consensus.*` da última rodada e responde
  `{"decided", "cause", "score", "scores", "rule", "rounds", "round", "contested"}`, o contrato
  que o comandante já esperava mais o número de rodadas. Se a última rodada ficou indecisa mas
  uma rodada anterior do mesmo loop decidiu (lidas do histórico `consensus.history`), a
  resposta traz a rodada decidida de maior pontuação com `contested: true`. Essa decisão
  contestada só informa o comandante e o humano: a remediação continua lendo `consensus.*` da
  última rodada, que está indecisa, e o comandante escala.

O gancho `revise` de `critique` é o único acréscimo ao núcleo e é opcional: sem ele, o
produtor refaz a partir só da crítica.

### Paridade de comportamento

O teste `test_offline_runs_keep_parity_with_the_golden`
(`apps/incident_responder/tests/test_incident_topologies.py`, marcador `parity`, rodado por
`make test-parity` e excluído de `make test`) roda os 15 cenários nas 9 variantes (135 execuções
roteirizadas); `make test` roda a mesma comparação só nas 4 variantes `hierarchical`, as únicas
cuja árvore mudou. Ambos comparam com `tests/golden/incident_topologies_parity.json`, gravado a
partir do código anterior à reconstrução: resultado da tarefa, consenso (decidido, causa,
pontuação), efeitos pedidos e seus estados, decisões de política (regra e nível de risco) e o
valor de cada avaliador. Os 135 resultados são idênticos. O golden também fixa a resposta da
investigação (`rounds`, `round`, `contested`), que não existia antes e por isso foi gravada do
código reconstruído: uma rodada, não contestada. Um portão que rejeita sempre quebra a paridade
(teste `test_a_gate_that_always_rejects_breaks_parity`). Nos roteiros offline o cético apoia
toda alegação da causa verdadeira e refuta as demais, então o portão aceita na primeira rodada e
o loop nunca dá uma segunda volta; a segunda rodada é exercitada por testes dedicados (rejeição
do cético leva os analistas a uma segunda rodada com os desafios no pedido; o limite de rodadas
é respeitado com 1 e 3).

O que muda de forma visível é só o roteamento interno das mensagens (`deliberation`,
`scrutiny` e `decision` aparecem na linha do tempo), por isso a saída dourada da demo
offline (`tests/golden/incident_eval_demo_bad_deploy.txt`) foi regravada; o resumo da demo é
o mesmo. No avaliador `handoffs_as_expected`, `decision` entra como folha esperada do
`hierarchical`, já que a árvore esperada é derivada de `build_root`.

### Limites conhecidos

- Com modelos ao vivo, cada rodada extra custa três analistas, o cético e o consenso, até
  `investigation_rounds - 1` rodadas extras (uma, no padrão) quando o cético contesta a causa
  líder ou nada é decidido. Isso substitui, e não soma a, a rodada extra que um comandante
  `react` pedia no `hierarchical` da versão auditada, já que ele não redelega a investigação;
  `investigation_rounds: 1` volta à passada única.
- No ambiente implantado cada execução, remediador incluído, roda inline na Lambda do worker,
  cujo limite é 900 s. Uma segunda rodada ao vivo soma as latências dos analistas e do cético
  de novo ao mesmo incidente; se ela não couber no tempo restante, a Lambda é encerrada no meio da
  execução e o incidente depende da reentrega pela fila e da reconciliação de tarefas
  paradas (`stale_after`), por isso o número de rodadas deve ser
  calibrado contra as latências medidas no Bedrock antes de subir `investigation_rounds`.
- Numa segunda rodada os analistas recebem os desafios, mas as alegações coletadas guardam
  só a causa canônica como hipótese (`parse_claims`), então o desafio é nomeado por analista,
  causa e veredicto, não pela frase original da alegação.
- Quando o limite de rodadas chega com a última rodada decidida, mas com a causa ainda
  contestada pelo cético, `decision` responde essa decisão com `contested: false`, porque
  `contested` só marca uma decisão de rodada anterior; a remediação lê `consensus.*` e age sobre
  ela, sujeita apenas à matriz de risco e à aprovação. O prompt do comandante manda escalar
  uma decisão contestada, mas nada no código impede a ação nesse caso.
- A composição `flat` não foi reconstruída, pelo motivo dado na tabela.
