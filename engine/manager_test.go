package engine_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/bkelceoglu/go-sd/engine"
)

func TestNew_UnifiesPythonPathAndDefaults(t *testing.T) {
	customVenv := filepath.Join("/opt", "go-sd", ".venv", "bin", "python")
	mgr := engine.New(engine.Config{PythonPath: customVenv})

	got := mgr.ConfigSnapshot()
	if got.PythonPath != customVenv {
		t.Fatalf("expected PythonPath %q, got %q", customVenv, got.PythonPath)
	}
	if got.OpenVINOPythonPath != customVenv {
		t.Fatalf("expected OpenVINOPythonPath %q, got %q", customVenv, got.OpenVINOPythonPath)
	}
	if mgr.ActiveEngine() != engine.EngineIPEX {
		t.Fatalf("expected default ActiveEngine %q, got %q", engine.EngineIPEX, mgr.ActiveEngine())
	}
}

func TestScanAvailableModels_DiscoversSafetensorsAndOpenVINO(t *testing.T) {
	tmpDir := t.TempDir()
	stDir := filepath.Join(tmpDir, "Stable-diffusion")
	ovDir := filepath.Join(tmpDir, "OpenVINO")
	ovModelDir := filepath.Join(ovDir, "sdxl-ov-fp16")

	if err := os.MkdirAll(stDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(ovModelDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stDir, "demo.safetensors"), []byte("weights"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ovModelDir, "model_index.json"), []byte("{}"), 0644); err != nil {
		t.Fatal(err)
	}

	mgr := engine.New(engine.Config{
		SafetensorsDir: stDir,
		OpenVINODir:    ovDir,
	})

	ipexModels := mgr.ScanAvailableModels("", engine.EngineIPEX)
	if len(ipexModels) != 1 || ipexModels[0].Name != "demo" {
		t.Fatalf("expected 1 safetensors model 'demo', got %+v", ipexModels)
	}

	ovModels := mgr.ScanAvailableModels("", engine.EngineOpenVINO)
	if len(ovModels) != 1 || ovModels[0].Name != "sdxl-ov-fp16" {
		t.Fatalf("expected 1 openvino model 'sdxl-ov-fp16', got %+v", ovModels)
	}
}
