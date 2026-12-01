package studio

import (
	"cmp"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
)

var loraCatalogMu sync.Mutex

// LoraEntry describes a discovered LoRA weight file and optional catalog metadata.
type LoraEntry struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	Filename      string   `json:"filename"`
	Path          string   `json:"path"`
	SizeMB        float64  `json:"size_mb"`
	DefaultWeight float64  `json:"default_weight"`
	TriggerWords  string   `json:"trigger_words,omitempty"`
	StyleIDs      []string `json:"style_ids,omitempty"`
	Keywords      []string `json:"keywords,omitempty"`
}

type loraCatalogRule struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	Filename      string   `json:"filename"`
	DefaultWeight float64  `json:"default_weight"`
	TriggerWords  string   `json:"trigger_words"`
	StyleIDs      []string `json:"style_ids"`
	Keywords      []string `json:"keywords"`
}

// LoraStore discovers .safetensors LoRAs in loraDir and resolves Auto/Manual selections.
type LoraStore struct {
	loraDir string
}

// NewLoraStore creates a LoraStore backed by loraDir.
func NewLoraStore(loraDir string) *LoraStore {
	return &LoraStore{loraDir: loraDir}
}

// List scans loraDir for .safetensors files and merges optional catalog.json rules.
func (s *LoraStore) List() ([]LoraEntry, error) {
	if s == nil || s.loraDir == "" {
		return []LoraEntry{}, nil
	}
	entries, err := os.ReadDir(s.loraDir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []LoraEntry{}, nil
		}
		return nil, err
	}

	catalog := loadLoraCatalog(filepath.Join(s.loraDir, "catalog.json"))
	result := make([]LoraEntry, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || strings.ToLower(filepath.Ext(entry.Name())) != ".safetensors" {
			continue
		}
		info, infoErr := entry.Info()
		var sizeMB float64
		if infoErr == nil {
			sizeMB = float64(info.Size()) / (1024 * 1024)
		}
		result = append(result, buildLoraEntry(s.loraDir, entry.Name(), sizeMB, catalog))
	}
	return result, nil
}

// Resolve picks a LoRA file path, weight, and trigger words for Auto, None, or Manual selection.
func (s *LoraStore) Resolve(selection, presetID, prompt string, requestedWeight float64) (string, float64, string) {
	mode := strings.TrimSpace(selection)
	if strings.EqualFold(mode, "none") {
		return "", 0, ""
	}
	loras, err := s.List()
	if err != nil || len(loras) == 0 {
		return "", 0, ""
	}
	if mode == "" || strings.EqualFold(mode, "auto") {
		return resolveAutoLora(loras, presetID, prompt)
	}
	return resolveManualLora(loras, mode, requestedWeight)
}

func resolveAutoLora(loras []LoraEntry, presetID, prompt string) (string, float64, string) {
	lowerPrompt := strings.ToLower(prompt)
	bestScore := 0
	var best LoraEntry
	for _, item := range loras {
		score := scoreLoraMatch(item, presetID, lowerPrompt)
		if score > bestScore {
			bestScore = score
			best = item
		}
	}
	if bestScore == 0 {
		return "", 0, ""
	}
	return best.Path, clampLoraWeight(best.DefaultWeight), best.TriggerWords
}

func resolveManualLora(loras []LoraEntry, target string, requestedWeight float64) (string, float64, string) {
	idx := slices.IndexFunc(loras, func(item LoraEntry) bool {
		return item.ID == target || item.Filename == target
	})
	if idx < 0 {
		return "", 0, ""
	}
	chosen := loras[idx]
	weight := requestedWeight
	if weight <= 0 {
		weight = chosen.DefaultWeight
	}
	return chosen.Path, clampLoraWeight(weight), chosen.TriggerWords
}

func scoreLoraMatch(item LoraEntry, presetID, lowerPrompt string) int {
	score := 0
	if presetID != "" && slices.Contains(item.StyleIDs, presetID) {
		score += 3
	}
	for _, kw := range item.Keywords {
		trimmed := strings.ToLower(strings.TrimSpace(kw))
		if trimmed != "" && strings.Contains(lowerPrompt, trimmed) {
			score += 2
		}
	}
	if len(item.StyleIDs) == 0 && len(item.Keywords) == 0 {
		score += scoreFilenameFallback(item.ID, presetID, lowerPrompt)
	}
	return score
}

func scoreFilenameFallback(id, presetID, lowerPrompt string) int {
	haystack := strings.ToLower(presetID + " " + lowerPrompt)
	tokens := strings.FieldsFunc(strings.ToLower(id), func(r rune) bool {
		return r == '_' || r == '-' || r == '.' || r == ' '
	})
	score := 0
	for _, tok := range tokens {
		if len(tok) < 3 || tok == "xl" || tok == "sdxl" || tok == "lora" || tok == "v1" || tok == "v2" {
			continue
		}
		if strings.Contains(haystack, tok) {
			score += 2
		}
	}
	return score
}

// UpsertCatalogEntry inserts or updates a LoRA rule in catalog.json.
func (s *LoraStore) UpsertCatalogEntry(entry LoraEntry) error {
	return s.writeCatalogEntry(entry, true)
}

// RegisterIfMissing appends a LoRA rule to catalog.json only if no matching entry exists.
func (s *LoraStore) RegisterIfMissing(entry LoraEntry) error {
	return s.writeCatalogEntry(entry, false)
}

func (s *LoraStore) writeCatalogEntry(entry LoraEntry, overwriteExisting bool) error {
	if s == nil || s.loraDir == "" || entry.Filename == "" {
		return nil
	}
	loraCatalogMu.Lock()
	defer loraCatalogMu.Unlock()

	if err := os.MkdirAll(s.loraDir, 0755); err != nil {
		return err
	}
	catalogPath := filepath.Join(s.loraDir, "catalog.json")
	var rules []loraCatalogRule
	if raw, err := os.ReadFile(catalogPath); err == nil {
		_ = json.Unmarshal(raw, &rules)
	}
	newRule := loraCatalogRule{
		ID:            cmp.Or(entry.ID, strings.TrimSuffix(entry.Filename, filepath.Ext(entry.Filename))),
		Name:          cmp.Or(entry.Name, entry.Filename),
		Filename:      entry.Filename,
		DefaultWeight: clampLoraWeight(entry.DefaultWeight),
		TriggerWords:  entry.TriggerWords,
		StyleIDs:      entry.StyleIDs,
		Keywords:      entry.Keywords,
	}
	idx := slices.IndexFunc(rules, func(r loraCatalogRule) bool {
		return r.Filename == newRule.Filename || (newRule.ID != "" && r.ID == newRule.ID)
	})
	if idx >= 0 {
		if !overwriteExisting {
			return nil
		}
		rules[idx] = newRule
	} else {
		rules = append(rules, newRule)
	}
	encoded, err := json.MarshalIndent(rules, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(catalogPath, append(encoded, '\n'), 0644)
}

func clampLoraWeight(w float64) float64 {
	if w <= 0 {
		return 0.7
	}
	if w < 0.1 {
		return 0.1
	}
	if w > 1.5 {
		return 1.5
	}
	return w
}

func buildLoraEntry(dir, filename string, sizeMB float64, catalog map[string]loraCatalogRule) LoraEntry {
	id := strings.TrimSuffix(filename, filepath.Ext(filename))
	rule, ok := catalog[filename]
	if !ok {
		rule, ok = catalog[id]
	}
	return LoraEntry{
		ID:            cmp.Or(rule.ID, id),
		Name:          cmp.Or(rule.Name, id),
		Filename:      filename,
		Path:          filepath.Join(dir, filename),
		SizeMB:        sizeMB,
		DefaultWeight: cmp.Or(rule.DefaultWeight, 0.7),
		TriggerWords:  rule.TriggerWords,
		StyleIDs:      rule.StyleIDs,
		Keywords:      rule.Keywords,
	}
}

func loadLoraCatalog(path string) map[string]loraCatalogRule {
	raw, err := os.ReadFile(path)
	if err != nil {
		return map[string]loraCatalogRule{}
	}
	var rules []loraCatalogRule
	if err := json.Unmarshal(raw, &rules); err != nil {
		return map[string]loraCatalogRule{}
	}
	out := make(map[string]loraCatalogRule, len(rules)*2)
	for _, r := range rules {
		if r.Filename != "" {
			out[r.Filename] = r
		}
		if r.ID != "" {
			out[r.ID] = r
		}
	}
	return out
}
