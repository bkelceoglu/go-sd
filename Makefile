.PHONY: all build dist setup setup-xpu setup-cuda setup-cpu setup-openvino test test-e2e test-race lint fmt vet check clean

BINARY_NAME=go-sd
BUILD_DIR=bin
DIST_DIR=dist
VENV_DIR=.venv
PYTHON_VERSION?=3.12
VERSION?=$(shell git describe --tags --always --dirty 2>/dev/null || echo 0.1.0-dev)
LDFLAGS=-s -w -X main.version=$(VERSION)

all: check build

build:
	@mkdir -p $(BUILD_DIR)
	CGO_ENABLED=0 go build -trimpath -ldflags="$(LDFLAGS)" -o $(BUILD_DIR)/$(BINARY_NAME) ./cmd

venv:
	@if [ -L $(VENV_DIR) ]; then rm -f $(VENV_DIR); fi
	@if [ ! -x $(VENV_DIR)/bin/python ]; then \
		if command -v uv >/dev/null 2>&1; then \
			uv venv --python $(PYTHON_VERSION) $(VENV_DIR); \
		else \
			python3 -m venv $(VENV_DIR); \
		fi; \
	fi

# Default setup: Intel Arc XPU (IPEX/PyTorch XPU) + OpenVINO GenAI in one standalone .venv
setup: setup-xpu

setup-xpu: venv
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(VENV_DIR)/bin/python --index-url https://download.pytorch.org/whl/xpu torch && \
		uv pip install --python $(VENV_DIR)/bin/python ".[diffusion,openvino]"; \
	else \
		$(VENV_DIR)/bin/pip install --upgrade pip && \
		$(VENV_DIR)/bin/pip install --index-url https://download.pytorch.org/whl/xpu torch && \
		$(VENV_DIR)/bin/pip install ".[diffusion,openvino]"; \
	fi

setup-cuda: venv
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(VENV_DIR)/bin/python torch && \
		uv pip install --python $(VENV_DIR)/bin/python ".[diffusion]"; \
	else \
		$(VENV_DIR)/bin/pip install --upgrade pip && \
		$(VENV_DIR)/bin/pip install torch && \
		$(VENV_DIR)/bin/pip install ".[diffusion]"; \
	fi

setup-cpu: venv
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(VENV_DIR)/bin/python --index-url https://download.pytorch.org/whl/cpu torch && \
		uv pip install --python $(VENV_DIR)/bin/python ".[diffusion,openvino]"; \
	else \
		$(VENV_DIR)/bin/pip install --upgrade pip && \
		$(VENV_DIR)/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch && \
		$(VENV_DIR)/bin/pip install ".[diffusion,openvino]"; \
	fi

setup-openvino: venv
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(VENV_DIR)/bin/python ".[openvino]"; \
	else \
		$(VENV_DIR)/bin/pip install --upgrade pip && \
		$(VENV_DIR)/bin/pip install ".[openvino]"; \
	fi

dist:
	@rm -rf $(DIST_DIR) && mkdir -p $(DIST_DIR)
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="$(LDFLAGS)" -o $(DIST_DIR)/$(BINARY_NAME)_$(VERSION)_linux_amd64 ./cmd
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="$(LDFLAGS)" -o $(DIST_DIR)/$(BINARY_NAME)_$(VERSION)_linux_arm64 ./cmd
	CGO_ENABLED=0 GOOS=darwin GOARCH=amd64 go build -trimpath -ldflags="$(LDFLAGS)" -o $(DIST_DIR)/$(BINARY_NAME)_$(VERSION)_darwin_amd64 ./cmd
	CGO_ENABLED=0 GOOS=darwin GOARCH=arm64 go build -trimpath -ldflags="$(LDFLAGS)" -o $(DIST_DIR)/$(BINARY_NAME)_$(VERSION)_darwin_arm64 ./cmd
	CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -trimpath -ldflags="$(LDFLAGS)" -o $(DIST_DIR)/$(BINARY_NAME)_$(VERSION)_windows_amd64.exe ./cmd
	cd $(DIST_DIR) && sha256sum * > checksums.txt

fmt:
	go fmt ./...

vet:
	go vet ./...

test:
	CGO_ENABLED=0 go test -v ./...

test-e2e:
	GO_SD_E2E=1 CGO_ENABLED=0 go test -v ./engine

test-race:
	go test -race ./...

lint:
	@if command -v golangci-lint >/dev/null 2>&1; then \
		golangci-lint run ./...; \
	else \
		echo "golangci-lint not installed, skipping (go vet passed)"; \
	fi

check: fmt vet test lint

clean:
	rm -rf $(BUILD_DIR) $(DIST_DIR)
