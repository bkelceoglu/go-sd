package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadSettingsJSON(t *testing.T) {
	cfg, err := Load("settings.json")
	if err != nil {
		t.Fatalf("Load(settings.json) returned error: %v", err)
	}

	if cfg.IPAdapter.MaxStyleImages != 4 {
		t.Fatalf("expected MaxStyleImages 4, got %d", cfg.IPAdapter.MaxStyleImages)
	}
	if cfg.IPAdapter.MaxSubjectImages != 5 {
		t.Fatalf("expected MaxSubjectImages 5, got %d", cfg.IPAdapter.MaxSubjectImages)
	}
	if cfg.IPAdapter.DefaultStyleBlendMode != "balanced" {
		t.Fatalf("expected DefaultStyleBlendMode balanced, got %q", cfg.IPAdapter.DefaultStyleBlendMode)
	}
	if cfg.IPAdapter.FGModelFile != "u2netp.onnx" {
		t.Fatalf("expected FGModelFile u2netp.onnx, got %q", cfg.IPAdapter.FGModelFile)
	}
	if cfg.IPAdapter.Cost.ConfirmMultiplier != 1.45 {
		t.Fatalf("expected ConfirmMultiplier 1.45, got %v", cfg.IPAdapter.Cost.ConfirmMultiplier)
	}
	if cfg.IPAdapter.Cost.ConfirmMinImages != 3 {
		t.Fatalf("expected ConfirmMinImages 3, got %d", cfg.IPAdapter.Cost.ConfirmMinImages)
	}
	if cfg.Server.DefaultDPI != 72 {
		t.Fatalf("expected DefaultDPI 72, got %d", cfg.Server.DefaultDPI)
	}
	if len(cfg.Server.DPIOptions) != 4 {
		t.Fatalf("expected 4 DPIOptions, got %d", len(cfg.Server.DPIOptions))
	}
	if len(cfg.Server.CanvasPresets) != 8 {
		t.Fatalf("expected 8 CanvasPresets, got %d", len(cfg.Server.CanvasPresets))
	}
}

func TestLoadPartialConfigAppliesReferenceFallbacks(t *testing.T) {
	tmpDir := t.TempDir()
	partialPath := filepath.Join(tmpDir, "partial.json")
	if err := os.WriteFile(partialPath, []byte(`{"server":{"port":9090}}`), 0o644); err != nil {
		t.Fatalf("failed to write temp config: %v", err)
	}

	cfg, err := Load(partialPath)
	if err != nil {
		t.Fatalf("Load(partial) returned error: %v", err)
	}

	def := Default()
	if cfg.Server.Port != 9090 {
		t.Fatalf("expected custom port 9090, got %d", cfg.Server.Port)
	}
	if cfg.IPAdapter.MaxStyleImages != def.IPAdapter.MaxStyleImages {
		t.Fatalf("expected fallback MaxStyleImages %d, got %d", def.IPAdapter.MaxStyleImages, cfg.IPAdapter.MaxStyleImages)
	}
	if cfg.IPAdapter.MaxSubjectImages != def.IPAdapter.MaxSubjectImages {
		t.Fatalf("expected fallback MaxSubjectImages %d, got %d", def.IPAdapter.MaxSubjectImages, cfg.IPAdapter.MaxSubjectImages)
	}
	if cfg.IPAdapter.DefaultStyleBlendMode != def.IPAdapter.DefaultStyleBlendMode {
		t.Fatalf("expected fallback DefaultStyleBlendMode %q, got %q", def.IPAdapter.DefaultStyleBlendMode, cfg.IPAdapter.DefaultStyleBlendMode)
	}
	if cfg.IPAdapter.Cost != def.IPAdapter.Cost {
		t.Fatalf("expected fallback ReferenceCost %+v, got %+v", def.IPAdapter.Cost, cfg.IPAdapter.Cost)
	}
	if cfg.Server.DefaultDPI != 72 || len(cfg.Server.DPIOptions) != 4 || len(cfg.Server.CanvasPresets) != 8 {
		t.Fatalf("expected fallback Server canvas/DPI config, got dpi=%d opts=%d presets=%d", cfg.Server.DefaultDPI, len(cfg.Server.DPIOptions), len(cfg.Server.CanvasPresets))
	}
}
