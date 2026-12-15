.PHONY: help test test-parity lint fmt demo-offline viz-offline viz mcp-offline mcp eval-offline eval-live report synth synth-local deploy destroy traffic-on traffic-off set-traffic-state require-confirm require-email require-api-url

STACKS := OrdersTarget OrdersSlo OrdersLoad IncidentAgent
LOAD_SCHEDULE ?= orders-load
BUDGET_EMAIL ?=
RESULTS ?= docs/report/results
EVAL_ARGS ?=
CONTEXT ?=
CDK ?= npx -y aws-cdk@2
API_URL ?=
VIZ_APP := apps/visualizer/src/visualizer/app.py
STREAMLIT := uv run streamlit run $(VIZ_APP) --server.address localhost --browser.gatherUsageStats false

help:
	@echo "test            run the unit tests"
	@echo "test-parity     run the full offline parity golden (135 scripted runs, ~2 min)"
	@echo "lint            check lint and formatting"
	@echo "fmt             fix lint and formatting"
	@echo "demo-offline    run the offline bad-deploy demo"
	@echo "viz-offline     open the Streamlit visualizer on the offline bad-deploy scenario"
	@echo "viz             open the visualizer on the deployed api (calls AWS; CONFIRM=yes API_URL=...)"
	@echo "mcp-offline     serve the MCP server over stdio on the offline bad-deploy scenario"
	@echo "mcp             serve the MCP server over stdio on the deployed api (calls AWS; CONFIRM=yes API_URL=...)"
	@echo "eval-offline    run the scenario x variant matrix on scripted models into $(RESULTS)"
	@echo "eval-live       run the matrix on Amazon Bedrock (costs money; CONFIRM=yes)"
	@echo "                extra evaluation flags: EVAL_ARGS='--scenarios noise --variants flat'"
	@echo "report          build the course report PDF from docs/report (offline)"
	@echo "synth           cdk synth through the CDK CLI (BUDGET_EMAIL=you@example.com)"
	@echo "synth-local     synthesize the four stacks into infra/cdk.out and check bundle sizes (BUDGET_EMAIL=...)"
	@echo "deploy          deploy the four stacks to AWS (costs money; CONFIRM=yes BUDGET_EMAIL=...)"
	@echo "destroy         delete the four stacks and their data (CONFIRM=yes BUDGET_EMAIL=...)"
	@echo "traffic-on      enable the load generator schedule (costs money; CONFIRM=yes)"
	@echo "traffic-off     disable the load generator schedule (CONFIRM=yes)"
	@echo "                extra CDK context for synth/deploy: CONTEXT='-c ticks=off -c model_ids=...'"
	@echo "                every AWS command: run only after explicit approval"

test:
	uv run pytest packages apps services infra

test-parity:
	uv run pytest -m parity apps/incident_responder/tests/test_incident_topologies.py

lint:
	uv run ruff check . && uv run ruff format --check .

fmt:
	uv run ruff format . && uv run ruff check --fix .

demo-offline:
	uv run python -m incident_responder demo --scenario bad-deploy --auto-approve

viz-offline:
	ROOM_OFFLINE=1 uv run python -m visualizer.live & trap 'kill %1' EXIT; \
	VIZ_ROOM_URL=http://127.0.0.1:8600 $(STREAMLIT)

viz: require-confirm require-api-url
	VIZ_MODE=remote API_URL=$(API_URL) $(STREAMLIT)

room: require-confirm require-api-url
	API_URL=$(API_URL) uv run python -m visualizer.live & trap 'kill %1' EXIT; \
	VIZ_ROOM_URL=http://127.0.0.1:8600 $(STREAMLIT)

mcp-offline:
	uv run python -m incident_responder.mcp_server --offline

mcp: require-confirm require-api-url
	API_URL=$(API_URL) uv run python -m incident_responder.mcp_server

require-api-url:
	@test -n "$(API_URL)" || { echo "set API_URL=<the IncidentAgent ApiUrl stack output>"; exit 1; }

eval-offline:
	uv run python -m incident_responder.evaluation offline --out $(RESULTS) $(EVAL_ARGS)

eval-live: require-confirm
	uv run python -m incident_responder.evaluation live --live --out $(RESULTS) $(EVAL_ARGS)

report:
	uv run python docs/report/build.py

require-email:
	@test -n "$(BUDGET_EMAIL)" || { echo "set BUDGET_EMAIL=<address for the budget alerts>"; exit 1; }

require-confirm:
	@echo "WARNING: this target calls AWS in the current account and may create, change or"
	@echo "delete billable resources. Run it only after explicit approval."
	@test "$(CONFIRM)" = "yes" || { echo "refusing: re-run with CONFIRM=yes"; exit 1; }

synth: require-email
	cd infra && $(CDK) synth --quiet -c budget_email=$(BUDGET_EMAIL) $(CONTEXT)

synth-local: require-email
	uv run python infra/app.py -c budget_email=$(BUDGET_EMAIL) $(CONTEXT)
	uv run python -m infra.bundle infra/cdk.out

deploy: require-confirm require-email
	cd infra && $(CDK) deploy $(STACKS) --require-approval broadening -c budget_email=$(BUDGET_EMAIL) $(CONTEXT)

destroy: require-confirm require-email
	cd infra && $(CDK) destroy --all --force -c budget_email=$(BUDGET_EMAIL) $(CONTEXT)

traffic-on: require-confirm
	$(MAKE) set-traffic-state STATE=ENABLED

traffic-off: require-confirm
	$(MAKE) set-traffic-state STATE=DISABLED

set-traffic-state: require-confirm
	@test -n "$(STATE)" || { echo "set STATE=ENABLED or STATE=DISABLED"; exit 1; }
	@current="$$(aws scheduler get-schedule --name $(LOAD_SCHEDULE) --region us-east-1)" && \
	aws scheduler update-schedule --name $(LOAD_SCHEDULE) --region us-east-1 --state $(STATE) \
		--schedule-expression "$$(printf '%s' "$$current" | python3 -c "import json,sys; print(json.load(sys.stdin)['ScheduleExpression'])")" \
		--flexible-time-window "$$(printf '%s' "$$current" | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['FlexibleTimeWindow']))")" \
		--target "$$(printf '%s' "$$current" | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)['Target']))")"
