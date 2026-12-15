# Incident responder (26E4_3)

Uma equipe de resposta a incidentes de plantão (on-call) formada por agentes, construída com
LangGraph. Ela observa um serviço real por meio de SLOs e error budgets, acorda sozinha quando um
alarme de burn rate dispara, investiga com wide events, deixa analistas independentes proporem
causas raiz, submete essas hipóteses a um cético e a um consenso ponderado, propõe uma correção
baseada em runbook e só age dentro da autonomia que o operador configurou sobre uma matriz de
risco determinística. Ações arriscadas esperam a aprovação de um humano (Telegram, API HTTP, MCP
ou terminal); depois, um auditor confere se o que foi feito corresponde às instruções e ao
registro.

Este é o projeto da disciplina INFNET 26E4_3 (sistemas multiagentes com LangGraph). O relatório
da disciplina, em português, relaciona cada item da rubrica ao código:
[docs/report/relatorio.md](docs/report/relatorio.md), gerado como
`anderson_correa_ai-agents_langgraph-multiagent.pdf` por `make report`.

## Por que agentes aqui

O domínio passa no teste "um chat faria isso?" em quatro pontos: ele roda sozinho (alarmes), age
em sistemas reais com permissões reais (um rollback move todo o tráfego), suas partes conferem
umas às outras porque as ações têm consequências (cético, consenso, auditor, matriz de risco) e
ele lembra ao longo do tempo (todo incidente resolvido deixa um postmortem na base de
conhecimento). Cada ator existe por um papel distinto, um conjunto distinto de permissões ou uma
verificação independente.

## Arquitetura

```mermaid
flowchart TD
    load[Load generator] --> orders[Orders service: API Gateway, Lambda alias live, DynamoDB]
    orders -->|wide events and EMF SLIs| cw[CloudWatch Logs and Metrics]
    cw -->|burn-rate alarms| eb[EventBridge rule]
    tg[Telegram webhook] --> sqs[SQS queue and DLQ]
    eb --> sqs
    tick[Scheduler tick, 1 min] --> sqs
    subgraph worker[Worker Lambda: Runtime, Gateway, Ledger, checkpoints]
        intake
        subgraph command[command: hierarchical]
            commander{{commander lead}}
            subgraph investigation[investigation: critique loop]
                analysts[fanout: metrics, change, events + collector]
                scrutiny[skeptic + consensus]
            end
            subgraph remediation[remediation]
                briefing --> remediator --> monitor
            end
        end
        closing --> auditor --> reporter --> escalation
    end
    analysts --> scrutiny
    scrutiny -->|challenged| analysts
    commander -->|delegate| investigation
    commander -->|delegate| remediation
    intake --> command
    command --> closing
    sqs --> worker
    worker -->|A2A over SigV4, optional| strands[Analyst Lambda: Strands events analyst]
    worker --> aws[(Bedrock, DynamoDB, S3, Secrets Manager)]
    worker -->|approvals and notices| tg
    api[Api Lambda: LangServe and inspection, IAM Function URL, same in-process system] --> aws
    viz[Streamlit visualizer] --> api
    mcp[MCP server, stdio] --> api
    worker -.->|traces| ls[LangSmith]
```

A Lambda da API roda o mesmo sistema em processo que o worker. Offline, todos os atores rodam em
um único processo, com adaptadores em memória, modelos roteirizados e um mundo simulado.

## As nove primitivas

O núcleo, independente de domínio, fica em [packages/primitives](packages/primitives/src/primitives);
cada primitiva ou acrescenta algo que o LangGraph não tem, ou se mapeia diretamente nele.

| Primitiva | O que é |
| --- | --- |
| Actor | Qualquer coisa que age: um agente LLM, um humano, uma função, um par A2A remoto ou um composto |
| Message | Um ato de fala tipado (`inform`, `request`, `propose`, `approve`, `reject`, `delegate`, `result`, `error`, `cancel`) |
| Task | Uma unidade de trabalho com ciclo de vida alinhado ao A2A; uma Task é uma thread do LangGraph |
| Capability | Uma `query` (sem efeitos colaterais) ou um `effect` que declara severidade, alcance e reversibilidade |
| Memory | Memória privada do ator, o quadro-negro da Task e o conhecimento global atrás de um contrato de busca |
| Policy | Matriz de risco determinística, perfis de autonomia, aprovações, watchdog, double-texting |
| Composition | `sequence`, `route`, `fanout`, `supervise`, `critique`; consenso ponderado como função pura |
| Port | A fronteira: HTTP com LangServe, Telegram, alarmes, agendamentos, MCP, A2A |
| Ledger | Registro append-only de toda mensagem, chamada, decisão de política e mudança de estado |

Tudo o que lê o sistema (linhas do tempo, visualizador, MCP, avaliação) é uma projeção do Ledger,
e todo backend é um adaptador: em memória para testes e modo offline; DynamoDB, Bedrock e
Telegram na AWS ([packages/adapters-aws](packages/adapters-aws/src/primitives_aws)).

## Início rápido (offline)

Nada aqui chama AWS, Bedrock ou LangSmith, e nenhuma chave é necessária. Requer Python 3.13 e
[uv](https://docs.astral.sh/uv/).

```bash
uv sync
make demo-offline   # composição hierárquica no cenário bad-deploy, com aprovação automática
make eval-offline   # 15 cenários x 9 variantes com modelos roteirizados -> docs/report/results
make viz-offline    # sala de incidentes com o cenário offline em localhost:8501; aprove o rollback pelo botão
make mcp-offline    # servidor MCP via stdio no mesmo cenário
make test           # testes unitários e de integração (moto e fakes substituem a AWS)
make report         # o PDF do relatório a partir de docs/report
```

`uv run python -m incident_responder demo --help` lista as opções de cenário, composição,
comandante e autonomia; sem `--auto-approve`, a demo pede a aprovação no terminal.

## Deploy

O deploy usa AWS CDK (quatro stacks: `OrdersTarget`, `OrdersSlo`, `OrdersLoad`,
`IncidentAgent`) em `us-east-1`. Todo passo que toca AWS, Telegram ou LangSmith custa dinheiro
ou altera uma conta real, e só roda com confirmação explícita: `make deploy` se recusa a
rodar sem `CONFIRM=yes`, e a stack cria um alerta do AWS Budgets em USD 10 e USD 25.

Pré-requisitos: credenciais da AWS configuradas, Node.js (o CDK roda via `npx aws-cdk@2`) e, uma
vez por conta e região, `cd infra && npx -y aws-cdk@2 bootstrap`.

```bash
make deploy CONFIRM=yes BUDGET_EMAIL=voce@exemplo.com   # as quatro stacks; a saída mostra o ApiUrl
make traffic-on CONFIRM=yes                              # liga o gerador de carga
make room CONFIRM=yes API_URL=<ApiUrl>                   # sala de incidentes ao vivo em localhost:8501
make destroy CONFIRM=yes BUDGET_EMAIL=voce@exemplo.com  # remove tudo
```

A sala de incidentes (`make room`) é a interface do sistema implantado: mostra o SLO e o burn
rate, o pipeline do incidente, o log dos agentes com o raciocínio de cada passo, o pedido de
aprovação (também enviado ao Telegram), o tráfego de checkout ao vivo e os postmortems. Para
provocar um incidente, publique uma nova versão da Lambda de pedidos com `BUILD_ID=v42`, aponte o
alias `live` para ela e grave `{"bad_build_error_rate": 1.0}` no parâmetro SSM `/orders/faults`:
o alarme de burn rate abre o incidente e os agentes investigam, pedem aprovação e fazem o
rollback.

## Avaliação

Dois datasets ficam no repositório e são enviados ao LangSmith nas execuções ao vivo: 15
cenários de incidente com gabarito (causa raiz, dimensões afetadas, ações corretas e proibidas) e
um conjunto de recuperação. Os avaliadores pontuam cada execução em três granularidades:

- resposta final: causa raiz, fatia afetada, ação, qualidade do postmortem (juiz LLM);
- passo: alegações fundamentadas nas próprias chamadas do ator (juiz LLM), escolha de ferramenta,
  acurácia do cético;
- trajetória: fontes obrigatórias consultadas, nenhum efeito proibido, repasses conforme o
  esperado, passos e custo.

`make eval-offline` escreve [docs/report/results/offline.md](docs/report/results/offline.md); a
primeira linha informa a origem dos dados. Os resultados offline rodam em modelos roteirizados e
validam o pipeline, não a qualidade do modelo. `make eval-live CONFIRM=yes` roda a mesma matriz
com modelos reais, depois de mostrar uma estimativa de custo e pedir confirmação. "Ao vivo" aqui
significa uma execução local nesta máquina: cada papel no modelo do Amazon Bedrock indicado em
`apps/incident_responder/config/app.yaml` e o juiz Amazon Nova Lite, contra o `SimulatedWorld`
determinístico de cada cenário, com armazenamento em memória, o analista Strands servido em
processo via A2A e aprovações aceitas automaticamente como `on-call`. Ela não exercita a stack
implantada. Os resultados são gravados localmente antes de qualquer envio ao LangSmith, de modo
que uma falha do LangSmith nunca perde uma execução paga.

## Mapa do repositório

| Caminho | O que contém |
| --- | --- |
| [packages/primitives](packages/primitives) | as primitivas do núcleo e os adaptadores em memória |
| [packages/adapters-aws](packages/adapters-aws) | adaptadores de DynamoDB, Bedrock, Telegram e A2A |
| [apps/incident_responder](apps/incident_responder) | atores, composições, capabilities, cenários, avaliação, servidor MCP, pontos de entrada das Lambdas |
| [apps/incident_responder/config](apps/incident_responder/config) | `app.yaml` (composição, comandante, autonomia) e `slos.yaml` |
| [apps/incident_responder/knowledge](apps/incident_responder/knowledge) | runbooks e postmortems sintéticos |
| [apps/visualizer](apps/visualizer) | o visualizador Streamlit e a sala de incidentes |
| [services/orders](services/orders) | o serviço de pedidos observado e seu gerador de carga |
| [infra](infra) | as stacks CDK e seus testes |
| [docs/report](docs/report) | as fontes do relatório da disciplina, a auditoria de padrões e os resultados gerados |

## Rubrica da disciplina

O relatório responde a cada item da rubrica da 26E4_3 em uma seção com o nome do item (1.1 a
5.6), com os arquivos que o implementam: [docs/report/relatorio.md](docs/report/relatorio.md). A
auditoria de padrões também é mantida separadamente:
[docs/report/pattern-audit.md](docs/report/pattern-audit.md).
