PYTHON ?= python
APP_DIR := mini-project/containerized_ml_api

.PHONY: install train test api docker-build docker-build-sagemaker compose-up compose-down k8s-validate
install:
	$(PYTHON) -m pip install -r requirements.txt
train:
	cd $(APP_DIR) && $(PYTHON) train_model.py
test: train
	cd $(APP_DIR) && pytest -q
api: train
	cd $(APP_DIR) && uvicorn ml_api.app:app --host 0.0.0.0 --port 8000
docker-build:
	docker build -f $(APP_DIR)/Dockerfile -t ai-engineer-ml-api:local $(APP_DIR)
docker-build-sagemaker:
	docker build -f $(APP_DIR)/Dockerfile.sagemaker -t churn-api-sagemaker:1.0.0 $(APP_DIR)
compose-up:
	cd $(APP_DIR) && docker compose up --build -d
compose-down:
	cd $(APP_DIR) && docker compose down
k8s-validate:
	kubectl apply --dry-run=client -f 03-kubernetes-ci-cd/k8s/
