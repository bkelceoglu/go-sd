package studio_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/bkelceoglu/go-sd/studio"
)

func TestStyleStore_LoadsJSONArraySingleObjectAndINI(t *testing.T) {
	dir := t.TempDir()

	arrayJSON := `[{"id":"style_a","name":"Style A","positive_suffix":"crisp ink","negative_prompt":"blurry"}]`
	singleJSON := `{"id":"style_b","name":"Style B","positive_suffix":"oil canvas","negative_prompt":"flat"}`
	iniContent := `
# Custom user INI style
[style_c]
name = Style C INI
positive_suffix = retro anime cel
negative_prompt = 3d render
`
	if err := os.WriteFile(filepath.Join(dir, "01_pack.json"), []byte(arrayJSON), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "02_single.json"), []byte(singleJSON), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "03_custom.ini"), []byte(iniContent), 0644); err != nil {
		t.Fatal(err)
	}

	store := studio.NewStyleStore(dir)
	presets, err := store.Presets()
	if err != nil {
		t.Fatalf("unexpected error loading presets: %v", err)
	}
	if len(presets) != 3 {
		t.Fatalf("expected 3 presets, got %d: %+v", len(presets), presets)
	}

	pos, neg := store.BuildPrompt("samurai cat", "style_c")
	if pos != "samurai cat, retro anime cel" || neg != "3d render" {
		t.Fatalf("unexpected BuildPrompt result: pos=%q neg=%q", pos, neg)
	}
}

func TestStyleStore_DefaultRepoStylesLoadCleanly(t *testing.T) {
	store := studio.NewStyleStore(filepath.Join("..", "styles"))
	presets, err := store.Presets()
	if err != nil {
		t.Fatalf("loading repository styles/ failed: %v", err)
	}
	if len(presets) < 17 {
		t.Fatalf("expected at least 17 presets in styles/, got %d", len(presets))
	}
}

func TestExpandWildcards_PicksValidChoice(t *testing.T) {
	out := studio.ExpandWildcards("cute {fox|owl} knight")
	if out != "cute fox knight" && out != "cute owl knight" {
		t.Fatalf("unexpected wildcard expansion: %q", out)
	}
	if strings.ContainsAny(out, "{}") {
		t.Fatalf("unexpanded braces remaining in %q", out)
	}
}
