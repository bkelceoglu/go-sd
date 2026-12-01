package studio

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoraStore_ListAndResolveAutoManualNone(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "anatomy_xl.safetensors"), []byte("weights"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "anime_lineart.safetensors"), []byte("weights"), 0644); err != nil {
		t.Fatal(err)
	}
	catalog := `[
  {
    "id": "anatomy_xl",
    "name": "Anatomy Detail XL",
    "filename": "anatomy_xl.safetensors",
    "default_weight": 0.75,
    "trigger_words": "natural anatomy",
    "style_ids": ["erotic_boudoir"],
    "keywords": ["nude", "boudoir"]
  }
]`
	if err := os.WriteFile(filepath.Join(dir, "catalog.json"), []byte(catalog), 0644); err != nil {
		t.Fatal(err)
	}

	store := NewLoraStore(dir)
	list, err := store.List()
	if err != nil {
		t.Fatalf("List failed: %v", err)
	}
	if len(list) != 2 {
		t.Fatalf("expected 2 LoRAs, got %d", len(list))
	}

	// Auto match by style preset and keyword
	path, weight, triggers := store.Resolve("auto", "erotic_boudoir", "candid nude portrait", 0.5)
	if filepath.Base(path) != "anatomy_xl.safetensors" || weight != 0.75 || triggers != "natural anatomy" {
		t.Fatalf("unexpected auto match: path=%q weight=%v triggers=%q", path, weight, triggers)
	}

	// Auto match with no matching rule -> empty
	path, weight, _ = store.Resolve("auto", "3d_render", "cyberpunk city", 0.7)
	if path != "" || weight != 0 {
		t.Fatalf("expected no auto match, got path=%q weight=%v", path, weight)
	}

	// None -> disabled
	path, _, _ = store.Resolve("none", "erotic_boudoir", "nude", 0.8)
	if path != "" {
		t.Fatalf("expected empty path for none, got %q", path)
	}

	// Manual selection with custom weight
	path, weight, _ = store.Resolve("anime_lineart", "", "anything", 0.9)
	if filepath.Base(path) != "anime_lineart.safetensors" || weight != 0.9 {
		t.Fatalf("unexpected manual match: path=%q weight=%v", path, weight)
	}

	// Filename fallback when catalog has no entry for a dropped file
	if err := os.WriteFile(filepath.Join(dir, "skin_detail_xl.safetensors"), []byte("weights"), 0644); err != nil {
		t.Fatal(err)
	}
	path, _, _ = store.Resolve("auto", "realistic_photo", "natural skin portrait", 0.7)
	if filepath.Base(path) != "skin_detail_xl.safetensors" {
		t.Fatalf("expected filename fallback match, got %q", path)
	}

	// UpsertCatalogEntry persists and updates rules cleanly
	if err := store.UpsertCatalogEntry(LoraEntry{
		ID:            "skin_detail_xl",
		Name:          "Skin Detail XL",
		Filename:      "skin_detail_xl.safetensors",
		DefaultWeight: 0.65,
		StyleIDs:      []string{"realistic_photo"},
	}); err != nil {
		t.Fatalf("UpsertCatalogEntry failed: %v", err)
	}
	path, weight, _ = store.Resolve("auto", "realistic_photo", "portrait", 0)
	if filepath.Base(path) != "skin_detail_xl.safetensors" || weight != 0.65 {
		t.Fatalf("unexpected upserted catalog match: path=%q weight=%v", path, weight)
	}

	// RegisterIfMissing must preserve existing curated catalog fields
	if err := store.RegisterIfMissing(LoraEntry{
		ID:            "skin_detail_xl",
		Name:          "Should Not Overwrite",
		Filename:      "skin_detail_xl.safetensors",
		DefaultWeight: 0.4,
		Keywords:      []string{"ignored"},
	}); err != nil {
		t.Fatalf("RegisterIfMissing failed: %v", err)
	}
	list, err = store.List()
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range list {
		if item.Filename == "skin_detail_xl.safetensors" && item.Name != "Skin Detail XL" {
			t.Fatalf("RegisterIfMissing overwrote curated entry: %+v", item)
		}
	}
}
