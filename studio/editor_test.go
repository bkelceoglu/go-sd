package studio

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/bkelceoglu/go-sd/config"
)

func TestNextEditedTargetAndHistory(t *testing.T) {
	outDir := t.TempDir()
	dateDir := filepath.Join(outDir, "16.12.2026")
	if err := os.MkdirAll(dateDir, 0755); err != nil {
		t.Fatal(err)
	}

	origPath := filepath.Join(dateDir, "img_1001.jpg")
	if err := os.WriteFile(origPath, []byte("orig"), 0644); err != nil {
		t.Fatal(err)
	}

	srv := &Server{
		pathsCfg: config.Paths{OutputDir: outDir},
	}

	_, targetRel, _, err := srv.nextEditedTarget("16.12.2026/img_1001.jpg")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if targetRel != "16.12.2026/img_1001-edited01.jpg" {
		t.Fatalf("expected 16.12.2026/img_1001-edited01.jpg, got %s", targetRel)
	}

	// Simulate existing edited01 and edited02, then branch from edited01 -> must become edited03
	_ = os.WriteFile(filepath.Join(dateDir, "img_1001-edited01.jpg"), []byte("e1"), 0644)
	_ = os.WriteFile(filepath.Join(dateDir, "img_1001-edited02.jpg"), []byte("e2"), 0644)

	_, branchedRel, _, err := srv.nextEditedTarget("16.12.2026/img_1001-edited01.jpg")
	if err != nil {
		t.Fatalf("unexpected branch error: %v", err)
	}
	if branchedRel != "16.12.2026/img_1001-edited03.jpg" {
		t.Fatalf("expected 16.12.2026/img_1001-edited03.jpg, got %s", branchedRel)
	}

	history := srv.listEditHistory("16.12.2026/img_1001-edited02.jpg")
	if len(history) != 3 {
		t.Fatalf("expected 3 history items, got %d", len(history))
	}
	if history[0].Filename != "16.12.2026/img_1001.jpg" ||
		history[1].Filename != "16.12.2026/img_1001-edited01.jpg" ||
		history[2].Filename != "16.12.2026/img_1001-edited02.jpg" {
		t.Fatalf("unexpected history order: %+v", history)
	}
}

func TestNextEditedTargetRejectsTraversal(t *testing.T) {
	srv := &Server{
		pathsCfg: config.Paths{OutputDir: t.TempDir()},
	}
	if _, _, _, err := srv.nextEditedTarget("../secret.jpg"); err == nil {
		t.Fatal("expected path traversal rejection")
	}
}
