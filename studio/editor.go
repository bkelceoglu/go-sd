package studio

import (
	"cmp"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
)

var editedSuffixRe = regexp.MustCompile(`(?i)-edited(\d+)$`)

func splitEditedStem(filename string) (baseStem, ext string, index int) {
	ext = filepath.Ext(filename)
	stem := strings.TrimSuffix(filepath.Base(filename), ext)
	if m := editedSuffixRe.FindStringSubmatch(stem); len(m) == 2 {
		n, _ := strconv.Atoi(m[1])
		return editedSuffixRe.ReplaceAllString(stem, ""), ext, n
	}
	return stem, ext, 0
}

func (s *Server) nextEditedTarget(sourceRel string) (cleanRel, targetRel, fullPath string, err error) {
	clean, ok := sanitizeOutputRelPath(sourceRel)
	if !ok {
		return "", "", "", errors.New("invalid source image path")
	}
	srcFull := filepath.Join(s.pathsCfg.OutputDir, clean)
	if info, statErr := os.Stat(srcFull); statErr != nil || info.IsDir() {
		return "", "", "", errors.New("source image not found")
	}

	dirRel := filepath.Dir(clean)
	dirFull := filepath.Join(s.pathsCfg.OutputDir, dirRel)
	baseStem, ext, maxIdx := splitEditedStem(clean)
	if ext == "" {
		ext = ".jpg"
	}

	entries, _ := os.ReadDir(dirFull)
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		stem, entryExt, idx := splitEditedStem(entry.Name())
		if strings.EqualFold(stem, baseStem) && strings.EqualFold(entryExt, ext) && idx > maxIdx {
			maxIdx = idx
		}
	}

	nextName := fmt.Sprintf("%s-edited%02d%s", baseStem, maxIdx+1, ext)
	targetRel = nextName
	if dirRel != "." && dirRel != "" {
		targetRel = path.Join(filepath.ToSlash(dirRel), nextName)
	}
	return filepath.ToSlash(clean), targetRel, filepath.Join(dirFull, nextName), nil
}

func (s *Server) listEditHistory(sourceRel string) []GeneratedImage {
	clean, ok := sanitizeOutputRelPath(sourceRel)
	if !ok {
		return []GeneratedImage{}
	}
	dirRel := filepath.Dir(clean)
	dateFolder := ""
	if dirRel != "." && dirRel != "" {
		dateFolder = filepath.ToSlash(dirRel)
	}
	dirFull := filepath.Join(s.pathsCfg.OutputDir, dirRel)
	baseStem, ext, _ := splitEditedStem(clean)

	entries, err := os.ReadDir(dirFull)
	if err != nil {
		return []GeneratedImage{}
	}

	type versioned struct {
		idx int
		img GeneratedImage
	}
	var items []versioned
	for _, entry := range entries {
		if entry.IsDir() || !isImageFile(entry.Name()) {
			continue
		}
		stem, entryExt, idx := splitEditedStem(entry.Name())
		if strings.EqualFold(stem, baseStem) && (ext == "" || strings.EqualFold(entryExt, ext)) {
			items = append(items, versioned{
				idx: idx,
				img: s.entryToGeneratedImage(dateFolder, dirFull, entry),
			})
		}
	}
	slices.SortFunc(items, func(a, b versioned) int {
		return cmp.Compare(a.idx, b.idx)
	})
	out := make([]GeneratedImage, len(items))
	for i, v := range items {
		out[i] = v.img
	}
	return out
}

func stageMaskDataURL(dataURL string, maxUploadMB int) (maskPath string, cleanup func(), err error) {
	noop := func() {}
	trimmed := strings.TrimSpace(dataURL)
	if trimmed == "" {
		return "", noop, nil
	}
	_, payload, found := strings.Cut(trimmed, ",")
	if !found {
		payload = trimmed
	}
	decoded, decErr := base64.StdEncoding.DecodeString(payload)
	if decErr != nil {
		return "", noop, errors.New("invalid mask image encoding")
	}
	maxBytes := max(1, maxUploadMB) * 1024 * 1024
	if len(decoded) > maxBytes {
		return "", noop, errors.New("mask payload exceeds upload limit")
	}
	f, tmpErr := os.CreateTemp("", "gosd-mask-*.png")
	if tmpErr != nil {
		return "", noop, tmpErr
	}
	tmpPath := f.Name()
	if _, wErr := f.Write(decoded); wErr != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return "", noop, wErr
	}
	_ = f.Close()
	return tmpPath, func() { _ = os.Remove(tmpPath) }, nil
}

func (s *Server) handleEditConfig(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, s.controlNetCfg)
}

func (s *Server) handleEditUpload(w http.ResponseWriter, r *http.Request) {
	maxMB := cmp.Or(s.ipAdapterCfg.MaxUploadMB, 15)
	r.Body = http.MaxBytesReader(w, r.Body, int64(maxMB+2)*1024*1024)

	var req struct {
		DataURL  string `json:"data_url"`
		Filename string `json:"filename"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid image upload payload")
		return
	}
	raw, ext, err := decodeUploadedImageDataURL(req.DataURL, req.Filename, maxMB)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	dateFolder, targetDir, err := s.todayDateFolder()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "failed to create date folder")
		return
	}
	baseName := fmt.Sprintf("sketch_%d%s", time.Now().UnixNano()/1000, ext)
	fullPath := filepath.Join(targetDir, baseName)
	if err := os.WriteFile(fullPath, raw, 0644); err != nil {
		writeError(w, http.StatusInternalServerError, "failed to save uploaded image")
		return
	}
	relSlash := path.Join(dateFolder, baseName)
	width, height := s.readImageDimensions(fullPath)
	writeJSON(w, http.StatusOK, GeneratedImage{
		ID:         relSlash,
		Filename:   relSlash,
		DateFolder: dateFolder,
		URL:        "/output/" + relSlash,
		Prompt:     strings.TrimSuffix(filepath.Base(cmp.Or(req.Filename, baseName)), ext),
		Width:      width,
		Height:     height,
		CreatedAt:  time.Now(),
	})
}

func decodeUploadedImageDataURL(dataURL, origName string, maxMB int) ([]byte, string, error) {
	trimmed := strings.TrimSpace(dataURL)
	if trimmed == "" {
		return nil, "", errors.New("image data is required")
	}
	header, payload, found := strings.Cut(trimmed, ",")
	if !found {
		payload = trimmed
	}
	decoded, err := base64.StdEncoding.DecodeString(payload)
	if err != nil {
		return nil, "", errors.New("invalid base64 image encoding")
	}
	if len(decoded) > max(1, maxMB)*1024*1024 {
		return nil, "", errors.New("uploaded image exceeds size limit")
	}
	ext := strings.ToLower(filepath.Ext(origName))
	if strings.Contains(header, "image/png") {
		ext = ".png"
	} else if strings.Contains(header, "image/webp") {
		ext = ".webp"
	} else if ext != ".png" && ext != ".webp" && ext != ".jpeg" && ext != ".jpg" {
		ext = ".jpg"
	}
	return decoded, ext, nil
}

func (s *Server) resolveControlNetModel(modelID string) config.ControlNetModel {
	for _, m := range s.controlNetCfg.Models {
		if m.ID == modelID {
			return m
		}
	}
	if len(s.controlNetCfg.Models) > 0 {
		return s.controlNetCfg.Models[0]
	}
	return config.DefaultControlNet().Models[0]
}

func (s *Server) handleEditHistory(w http.ResponseWriter, r *http.Request) {
	file := r.URL.Query().Get("file")
	writeJSON(w, http.StatusOK, map[string]any{
		"history": s.listEditHistory(file),
	})
}

func (s *Server) handleEdit(w http.ResponseWriter, r *http.Request) {
	maxBody := int64(cmp.Or(s.ipAdapterCfg.MaxUploadMB, 15)) * 1024 * 1024
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)

	var req EditImageRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid edit request payload")
		return
	}
	sendEvent := startSSEStream(w)

	if s.manager.ActiveEngine() == engine.EngineOpenVINO {
		sendEvent(map[string]any{
			"status": "error",
			"error":  "Image Edit Mode requires the PyTorch (IPEX / CUDA / CPU) engine.",
		})
		return
	}
	mode := strings.ToLower(cmp.Or(strings.TrimSpace(req.Mode), "inpaint"))
	rawPrompt := strings.TrimSpace(req.Prompt)
	rawNeg := strings.TrimSpace(req.NegativePrompt)
	if mode == "erase_object" {
		if rawPrompt == "" {
			rawPrompt = "seamless natural background matching surrounding environment, clean empty space, consistent texture and lighting"
		}
		if rawNeg == "" {
			rawNeg = "object, person, subject, artifact, blemish, text, watermark"
		}
	} else if rawPrompt == "" {
		sendEvent(map[string]any{"status": "error", "error": "Please enter an edit instruction prompt."})
		return
	}

	cleanSrc, targetRel, targetFull, err := s.nextEditedTarget(req.SourceFilename)
	if err != nil {
		sendEvent(map[string]any{"status": "error", "error": err.Error()})
		return
	}

	maskPath, cleanupMask, err := stageMaskDataURL(req.MaskDataURL, cmp.Or(s.ipAdapterCfg.MaxUploadMB, 15))
	if err != nil {
		sendEvent(map[string]any{"status": "error", "error": err.Error()})
		return
	}
	defer cleanupMask()

	usesMask := mode == "inpaint" || mode == "erase_object"
	if usesMask && maskPath == "" {
		sendEvent(map[string]any{"status": "error", "error": "Please paint a mask on the area to edit, or switch to Full Img2Img mode."})
		return
	}

	engineMode := mode
	defaultDenoise := 0.65
	defaultPadding := 48
	fillMasked := false
	if mode == "erase_object" {
		engineMode = "lama"
	}
	finalPos, finalNeg := s.composePrompts(rawPrompt, req.PresetID, rawNeg, false)

	var loraPath string
	var loraWeight float64
	if s.loras != nil && engineMode != "lama" {
		var triggers string
		loraPath, loraWeight, triggers = s.loras.Resolve(req.LoraID, req.PresetID, rawPrompt, req.LoraWeight)
		if triggers != "" {
			finalPos = strings.TrimSpace(triggers + ", " + finalPos)
		}
	}

	var cnRepoID, cnCacheDir, cnPreproc string
	var cnScale, cnEnd float64
	if engineMode == "controlnet" {
		cnModel := s.resolveControlNetModel(req.ControlNetModelID)
		cnRepoID = cnModel.RepoID
		cnCacheDir = s.pathsCfg.ControlNetDir
		cnScale = cmp.Or(req.ControlNetScale, s.controlNetCfg.DefaultScale, 0.75)
		cnEnd = cmp.Or(req.ControlNetEnd, s.controlNetCfg.DefaultEnd, 0.85)
		cnPreproc = cmp.Or(strings.TrimSpace(req.ControlNetPreprocessor), "sketch_invert")
	}

	jobReq := engine.JobRequest{
		Command:                "edit",
		Prompt:                 finalPos,
		NegativePrompt:         finalNeg,
		Steps:                  cmp.Or(req.Steps, 24),
		CFGScale:               cmp.Or(req.CFGScale, 6.5),
		Seed:                   req.Seed,
		Scheduler:              cmp.Or(req.Scheduler, "euler_a"),
		LoraPath:               loraPath,
		LoraWeight:             loraWeight,
		OutputPath:             targetFull,
		EditSourcePath:         filepath.Join(s.pathsCfg.OutputDir, filepath.FromSlash(cleanSrc)),
		EditMaskPath:           maskPath,
		EditMode:               engineMode,
		EditInpaintArea:        cmp.Or(strings.TrimSpace(req.InpaintArea), "only_masked"),
		EditDenoise:            cmp.Or(req.Denoise, defaultDenoise),
		EditPadding:            cmp.Or(req.Padding, defaultPadding),
		EditMaskBlur:           cmp.Or(req.MaskBlur, 10),
		EditFillMasked:         fillMasked,
		ControlNetRepoID:       cnRepoID,
		ControlNetCacheDir:     cnCacheDir,
		ControlNetScale:        cnScale,
		ControlNetEnd:          cnEnd,
		ControlNetPreprocessor: cnPreproc,
	}

	res, err := s.manager.GenerateWithProgress(r.Context(), jobReq, func(prog engine.JobProgress) {
		sendEvent(map[string]any{
			"status":        "progress",
			"step":          prog.Step,
			"total_steps":   prog.TotalSteps,
			"percentage":    prog.Percentage,
			"preview":       prog.Preview,
			"stage_message": prog.StageMessage,
		})
	})
	if err != nil {
		log.Printf("[STUDIO ERROR] Edit failed: %v", err)
		sendEvent(map[string]any{"status": "error", "error": err.Error()})
		return
	}

	dateFolder := ""
	if dir := path.Dir(targetRel); dir != "." && dir != "" {
		dateFolder = dir
	}
	img := GeneratedImage{
		ID:             targetRel,
		Filename:       targetRel,
		DateFolder:     dateFolder,
		URL:            "/output/" + targetRel,
		Prompt:         req.Prompt,
		NegativePrompt: req.NegativePrompt,
		Seed:           res.Seed,
		Width:          res.Width,
		Height:         res.Height,
		ElapsedSeconds: res.ElapsedSeconds,
	}
	sendEvent(map[string]any{
		"status":  "complete",
		"image":   img,
		"history": s.listEditHistory(targetRel),
	})
}
