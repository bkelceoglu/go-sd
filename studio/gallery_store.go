package studio

import (
	"cmp"
	"image"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

func (s *Server) todayDateFolder() (dateName string, fullDir string, err error) {
	layout := cmp.Or(s.pathsCfg.DateFolderLayout, "02.01.2006")
	dateName = time.Now().Format(layout)
	fullDir = filepath.Join(s.pathsCfg.OutputDir, dateName)
	return dateName, fullDir, os.MkdirAll(fullDir, 0755)
}

func (s *Server) scanAllGalleryImages() []GeneratedImage {
	topEntries, err := os.ReadDir(s.pathsCfg.OutputDir)
	if err != nil {
		return []GeneratedImage{}
	}
	results := []GeneratedImage{}
	for _, entry := range topEntries {
		if isIgnoredOutputEntry(entry.Name()) {
			continue
		}
		if entry.IsDir() {
			results = append(results, s.scanDateDirectory(entry.Name())...)
		} else if isImageFile(entry.Name()) {
			results = append(results, s.entryToGeneratedImage("", s.pathsCfg.OutputDir, entry))
		}
	}
	slices.SortFunc(results, func(a, b GeneratedImage) int {
		return b.CreatedAt.Compare(a.CreatedAt)
	})
	return results
}

func isIgnoredOutputEntry(name string) bool {
	return name == "" || strings.HasPrefix(name, ".") || strings.EqualFold(name, "bundles")
}

func (s *Server) scanDateDirectory(dateFolder string) []GeneratedImage {
	dirPath := filepath.Join(s.pathsCfg.OutputDir, dateFolder)
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return nil
	}
	items := make([]GeneratedImage, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() && isImageFile(entry.Name()) {
			items = append(items, s.entryToGeneratedImage(dateFolder, dirPath, entry))
		}
	}
	return items
}

func (s *Server) entryToGeneratedImage(dateFolder, dirPath string, entry os.DirEntry) GeneratedImage {
	modTime := time.Now()
	if info, err := entry.Info(); err == nil && info != nil {
		modTime = info.ModTime()
	}
	relSlash := entry.Name()
	if dateFolder != "" {
		relSlash = path.Join(dateFolder, entry.Name())
	}
	width, height := s.readImageDimensions(filepath.Join(dirPath, entry.Name()))
	return GeneratedImage{
		ID:         relSlash,
		Filename:   relSlash,
		DateFolder: dateFolder,
		URL:        "/output/" + relSlash,
		Prompt:     strings.TrimSuffix(entry.Name(), filepath.Ext(entry.Name())),
		Width:      width,
		Height:     height,
		CreatedAt:  modTime,
	}
}

func (s *Server) readImageDimensions(fullPath string) (width int, height int) {
	defW := cmp.Or(s.serverCfg.DefaultWidth, 1024)
	defH := cmp.Or(s.serverCfg.DefaultHeight, 1024)
	f, err := os.Open(fullPath)
	if err != nil {
		return defW, defH
	}
	defer f.Close()

	cfg, _, err := image.DecodeConfig(f)
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return defW, defH
	}
	return cfg.Width, cfg.Height
}

func (s *Server) deleteImagesSafely(relPaths []string) int {
	root, err := os.OpenRoot(s.pathsCfg.OutputDir)
	if err != nil {
		return 0
	}
	defer root.Close()

	deleted := 0
	for _, raw := range relPaths {
		clean, ok := sanitizeOutputRelPath(raw)
		if !ok {
			continue
		}
		if err := root.Remove(clean); err == nil {
			deleted++
			removeParentIfEmpty(root, clean)
		}
	}
	return deleted
}

func removeParentIfEmpty(root *os.Root, cleanRel string) {
	parent := filepath.Dir(cleanRel)
	if parent != "." && parent != "" {
		_ = root.Remove(parent)
	}
}

func (s *Server) resolveExistingImagePaths(selected []string) []string {
	root, err := os.OpenRoot(s.pathsCfg.OutputDir)
	if err != nil {
		return nil
	}
	defer root.Close()

	paths := make([]string, 0, len(selected))
	for _, raw := range selected {
		clean, ok := sanitizeOutputRelPath(raw)
		if !ok {
			continue
		}
		if info, statErr := root.Stat(clean); statErr == nil && !info.IsDir() {
			paths = append(paths, filepath.Join(s.pathsCfg.OutputDir, clean))
		}
	}
	return paths
}

func sanitizeOutputRelPath(raw string) (string, bool) {
	clean := filepath.Clean(filepath.FromSlash(strings.TrimSpace(raw)))
	if clean == "." || clean == "" || filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
		return "", false
	}
	firstSeg, _, _ := strings.Cut(filepath.ToSlash(clean), "/")
	if isIgnoredOutputEntry(firstSeg) {
		return "", false
	}
	return clean, true
}
