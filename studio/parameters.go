package studio

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
)

var (
	wildcardRegex      = regexp.MustCompile(`\{([^{}]+)\}`)
	styleIDCleanup     = regexp.MustCompile(`[^a-z0-9_]+`)
	leadingNumPrefixRe = regexp.MustCompile(`^\d+[_-]+`)
	styleFileMu        sync.Mutex
)

const userStylesFilename = "50_user_styles.json"

// StylePreset defines a user-extensible prompt modifier recipe loaded from styles/.
type StylePreset struct {
	ID             string `json:"id"`
	Name           string `json:"name"`
	Category       string `json:"category,omitempty"`
	PositiveSuffix string `json:"positive_suffix"`
	NegativePrompt string `json:"negative_prompt"`
}

// StyleStore loads style presets dynamically from JSON and INI files on disk.
type StyleStore struct {
	stylesDir string
}

// NewStyleStore creates a StyleStore backed by stylesDir.
func NewStyleStore(stylesDir string) *StyleStore {
	return &StyleStore{stylesDir: stylesDir}
}

// Presets reads all .json and .ini files in stylesDir sorted by filename.
func (s *StyleStore) Presets() ([]StylePreset, error) {
	entries, err := os.ReadDir(s.stylesDir)
	if err != nil {
		return nil, fmt.Errorf("reading styles directory %s: %w", s.stylesDir, err)
	}
	presets := []StylePreset{}
	seen := map[string]int{}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		loaded, parseErr := loadStyleFile(filepath.Join(s.stylesDir, entry.Name()))
		if parseErr != nil {
			return nil, parseErr
		}
		category := categoryFromFilename(entry.Name())
		for i := range loaded {
			if strings.TrimSpace(loaded[i].Category) == "" {
				loaded[i].Category = category
			}
		}
		presets = mergePresets(presets, loaded, seen)
	}
	return presets, nil
}

func categoryFromFilename(filename string) string {
	base := strings.TrimSuffix(filename, filepath.Ext(filename))
	base = leadingNumPrefixRe.ReplaceAllString(base, "")
	words := strings.FieldsFunc(base, func(r rune) bool {
		return r == '_' || r == '-'
	})
	if len(words) == 0 {
		return "General"
	}
	for i, w := range words {
		words[i] = formatCategoryWord(w)
	}
	return strings.Join(words, " ")
}

func formatCategoryWord(word string) string {
	lower := strings.ToLower(word)
	switch lower {
	case "3d", "2d", "hd", "ai":
		return strings.ToUpper(lower)
	default:
		return strings.ToUpper(lower[:1]) + lower[1:]
	}
}

// BuildPrompt applies presetID from stylesDir to userPrompt.
func (s *StyleStore) BuildPrompt(userPrompt, presetID string) (positive string, negative string) {
	trimmed := strings.TrimSpace(userPrompt)
	presets, err := s.Presets()
	if err != nil || len(presets) == 0 {
		return trimmed, ""
	}
	selected := findPresetOrFirst(presets, presetID)
	if selected.PositiveSuffix == "" {
		return trimmed, selected.NegativePrompt
	}
	return fmt.Sprintf("%s, %s", trimmed, selected.PositiveSuffix), selected.NegativePrompt
}

// SanitizeStyleID normalizes a style ID (falling back to fallbackName) into [a-z0-9_]+.
func SanitizeStyleID(raw, fallbackName string) string {
	candidate := strings.ToLower(strings.TrimSpace(cmp.Or(raw, fallbackName)))
	candidate = styleIDCleanup.ReplaceAllString(candidate, "_")
	return strings.Trim(candidate, "_")
}

// SaveCustomPreset validates and atomically upserts preset into styles/50_user_styles.json.
func (s *StyleStore) SaveCustomPreset(preset StylePreset) (StylePreset, error) {
	if s == nil || s.stylesDir == "" {
		return StylePreset{}, errors.New("styles directory is not configured")
	}
	preset.Name = strings.TrimSpace(preset.Name)
	preset.PositiveSuffix = strings.TrimSpace(preset.PositiveSuffix)
	preset.NegativePrompt = strings.TrimSpace(preset.NegativePrompt)
	if preset.Name == "" {
		return StylePreset{}, errors.New("style name is required")
	}
	if preset.PositiveSuffix == "" {
		return StylePreset{}, errors.New("positive prompt suffix is required")
	}
	preset.ID = SanitizeStyleID(preset.ID, preset.Name)
	if preset.ID == "" || preset.ID == "raw_custom" {
		return StylePreset{}, errors.New("style id is invalid or reserved")
	}

	styleFileMu.Lock()
	defer styleFileMu.Unlock()

	if err := os.MkdirAll(s.stylesDir, 0755); err != nil {
		return StylePreset{}, fmt.Errorf("creating styles directory: %w", err)
	}
	targetPath := filepath.Join(s.stylesDir, userStylesFilename)
	existing, err := loadExistingUserStyles(targetPath)
	if err != nil {
		return StylePreset{}, err
	}
	existing = upsertUserStyle(existing, preset)
	if err := writeJSONAtomic(targetPath, existing); err != nil {
		return StylePreset{}, err
	}
	return preset, nil
}

func loadExistingUserStyles(path string) ([]StylePreset, error) {
	list, err := parseStyleJSON(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []StylePreset{}, nil
		}
		return nil, err
	}
	if list == nil {
		return []StylePreset{}, nil
	}
	return list, nil
}

func upsertUserStyle(list []StylePreset, incoming StylePreset) []StylePreset {
	idx := slices.IndexFunc(list, func(p StylePreset) bool {
		return p.ID == incoming.ID
	})
	if idx >= 0 {
		list[idx] = incoming
		return list
	}
	return append(list, incoming)
}

func writeJSONAtomic(targetPath string, data any) error {
	encoded, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return fmt.Errorf("encoding user styles: %w", err)
	}
	tmp, err := os.CreateTemp(filepath.Dir(targetPath), ".styles_*.json")
	if err != nil {
		return fmt.Errorf("creating temp styles file: %w", err)
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(append(encoded, '\n')); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return fmt.Errorf("writing temp styles file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, targetPath); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("committing user styles file: %w", err)
	}
	return nil
}

func findPresetOrFirst(presets []StylePreset, presetID string) StylePreset {
	idx := slices.IndexFunc(presets, func(p StylePreset) bool {
		return p.ID == presetID
	})
	if idx >= 0 {
		return presets[idx]
	}
	return presets[0]
}

func mergePresets(dst, incoming []StylePreset, seen map[string]int) []StylePreset {
	for _, p := range incoming {
		if p.ID == "" || p.Name == "" {
			continue
		}
		if idx, exists := seen[p.ID]; exists {
			dst[idx] = p
			continue
		}
		seen[p.ID] = len(dst)
		dst = append(dst, p)
	}
	return dst
}

func loadStyleFile(path string) ([]StylePreset, error) {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".json":
		return parseStyleJSON(path)
	case ".ini":
		return parseStyleINI(path)
	default:
		return nil, nil
	}
}

func parseStyleJSON(path string) ([]StylePreset, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading style file %s: %w", filepath.Base(path), err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, nil
	}
	if trimmed[0] == '[' {
		var list []StylePreset
		if err := json.Unmarshal(trimmed, &list); err != nil {
			return nil, fmt.Errorf("parsing style array %s: %w", filepath.Base(path), err)
		}
		return list, nil
	}
	var single StylePreset
	if err := json.Unmarshal(trimmed, &single); err != nil {
		return nil, fmt.Errorf("parsing style object %s: %w", filepath.Base(path), err)
	}
	return []StylePreset{single}, nil
}

func parseStyleINI(path string) ([]StylePreset, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading ini style %s: %w", filepath.Base(path), err)
	}
	presets := []StylePreset{}
	var current *StylePreset

	scanner := bufio.NewScanner(bytes.NewReader(raw))
	for scanner.Scan() {
		current = applyINILine(strings.TrimSpace(scanner.Text()), current, &presets)
	}
	if current != nil {
		presets = append(presets, *current)
	}
	return presets, scanner.Err()
}

func applyINILine(line string, current *StylePreset, presets *[]StylePreset) *StylePreset {
	if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
		return current
	}
	if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
		if current != nil {
			*presets = append(*presets, *current)
		}
		id := strings.TrimSpace(line[1 : len(line)-1])
		return &StylePreset{ID: id, Name: id}
	}
	if current != nil {
		assignINIField(current, line)
	}
	return current
}

func assignINIField(target *StylePreset, line string) {
	key, val, ok := strings.Cut(line, "=")
	if !ok {
		return
	}
	val = strings.TrimSpace(val)
	switch strings.ToLower(strings.TrimSpace(key)) {
	case "name":
		target.Name = val
	case "positive_suffix", "positive", "prompt":
		target.PositiveSuffix = val
	case "negative_prompt", "negative":
		target.NegativePrompt = val
	}
}

// NegativePreset defines a reusable negative prompt template loaded from negatives/.
type NegativePreset struct {
	ID             string `json:"id"`
	Name           string `json:"name"`
	NegativePrompt string `json:"negative_prompt"`
}

// NegativeStore loads negative presets dynamically from JSON and INI files on disk.
type NegativeStore struct {
	store *StyleStore
}

// NewNegativeStore creates a NegativeStore backed by negativesDir.
func NewNegativeStore(negativesDir string) *NegativeStore {
	return &NegativeStore{store: NewStyleStore(negativesDir)}
}

// Presets reads all .json and .ini negative presets sorted by filename.
func (n *NegativeStore) Presets() ([]NegativePreset, error) {
	if n == nil || n.store == nil {
		return []NegativePreset{}, nil
	}
	raw, err := n.store.Presets()
	if err != nil {
		return nil, err
	}
	out := make([]NegativePreset, 0, len(raw))
	for _, p := range raw {
		out = append(out, NegativePreset{
			ID:             p.ID,
			Name:           p.Name,
			NegativePrompt: p.NegativePrompt,
		})
	}
	return out, nil
}

// ExpandWildcards resolves `{optionA|optionB}` tokens randomly using math/rand/v2.
func ExpandWildcards(prompt string) string {
	return wildcardRegex.ReplaceAllStringFunc(prompt, func(match string) string {
		inner := strings.Trim(match, "{}")
		options := strings.Split(inner, "|")
		if len(options) == 0 {
			return match
		}
		return strings.TrimSpace(options[rand.IntN(len(options))])
	})
}
