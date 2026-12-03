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
	if presets[0].Category != "Pack" || presets[2].Category != "Custom" {
		t.Fatalf("unexpected categories: [0]=%q [2]=%q", presets[0].Category, presets[2].Category)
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
	for _, p := range presets {
		if strings.TrimSpace(p.Category) == "" {
			t.Fatalf("preset %q has empty Category", p.ID)
		}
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

func TestStyleStore_SaveCustomPreset(t *testing.T) {
	dir := t.TempDir()
	store := studio.NewStyleStore(dir)

	saved, err := store.SaveCustomPreset(studio.StylePreset{
		ID:             "Custom Oil Glow!",
		Name:           "Custom Oil Glow",
		PositiveSuffix: "oil painting, warm light",
		NegativePrompt: "photograph, blurry",
	})
	if err != nil {
		t.Fatalf("SaveCustomPreset failed: %v", err)
	}
	if saved.ID != "custom_oil_glow" {
		t.Fatalf("expected sanitized ID custom_oil_glow, got %q", saved.ID)
	}

	// Upsert same ID should update without duplicating
	_, err = store.SaveCustomPreset(studio.StylePreset{
		ID:             "custom_oil_glow",
		Name:           "Custom Oil Glow v2",
		PositiveSuffix: "oil painting, golden hour",
		NegativePrompt: "photograph",
	})
	if err != nil {
		t.Fatalf("SaveCustomPreset update failed: %v", err)
	}

	presets, err := store.Presets()
	if err != nil {
		t.Fatalf("Presets failed: %v", err)
	}
	if len(presets) != 1 || presets[0].Name != "Custom Oil Glow v2" {
		t.Fatalf("unexpected presets after upsert: %+v", presets)
	}

	// Reserved or empty validations
	if _, err := store.SaveCustomPreset(studio.StylePreset{ID: "raw_custom", Name: "X", PositiveSuffix: "a"}); err == nil {
		t.Fatal("expected error for reserved raw_custom id")
	}
	if _, err := store.SaveCustomPreset(studio.StylePreset{ID: "abc", Name: "", PositiveSuffix: "a"}); err == nil {
		t.Fatal("expected error for empty name")
	}
}
