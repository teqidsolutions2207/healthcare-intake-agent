.PHONY: install test demo chat ui mcp up down

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -q

demo:
	CLINIC_TODAY=2027-01-04 python -m clinic_agent.cli --demo -v

chat:
	python -m clinic_agent.cli -v

ui:
	streamlit run app/streamlit_app.py

mcp:
	python -m clinic_agent.mcp_server

up:
	docker compose up --build

down:
	docker compose down
