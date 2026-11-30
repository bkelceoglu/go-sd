package studio

import (
	"archive/zip"
	"bytes"
	"cmp"
	"encoding/csv"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"text/template"
	"time"

	"github.com/bkelceoglu/go-sd/config"
)

type bundleArtifacts struct {
	bundleID    string
	zipFilename string
	coverPath   string
	csvPath     string
	tags        []string
	description string
}

type templateVars struct {
	Title    string
	Platform string
	Count    int
	Date     string
}

// Exporter packages generated artworks into digital storefront bundles.
type Exporter struct {
	outputDir string
	cfg       config.Export
}

// NewExporter constructs an Exporter using externalized Export settings.
func NewExporter(outputDir string, cfg config.Export) *Exporter {
	return &Exporter{
		outputDir: outputDir,
		cfg:       cfg,
	}
}

// Export builds the cover collage, optional Etsy CSV, license, and ZIP bundle.
func (e *Exporter) Export(req ExportRequest) (*ExportResult, error) {
	bundleID := fmt.Sprintf("bundle_%d", time.Now().Unix())
	bundleDir := filepath.Join(e.outputDir, "bundles", bundleID)
	if err := os.MkdirAll(bundleDir, 0755); err != nil {
		return nil, fmt.Errorf("creating bundle directory: %w", err)
	}

	artifacts, err := e.generateBundleFiles(bundleID, bundleDir, req)
	if err != nil {
		return nil, err
	}
	return buildExportResult(req, artifacts), nil
}

func (e *Exporter) generateBundleFiles(bundleID, bundleDir string, req ExportRequest) (bundleArtifacts, error) {
	tags := e.generateTags(req.CustomTags)
	desc, err := e.renderDescription(req.Title, req.Platform, len(req.SelectedFiles))
	if err != nil {
		return bundleArtifacts{}, err
	}
	coverPath, err := e.createCoverImage(bundleDir, req.SelectedFiles, req.Platform)
	if err != nil {
		return bundleArtifacts{}, fmt.Errorf("generating cover image: %w", err)
	}
	csvPath, err := e.maybeWriteEtsyCSV(bundleDir, req, tags, desc)
	if err != nil {
		return bundleArtifacts{}, fmt.Errorf("generating etsy csv: %w", err)
	}
	zipFilename, err := e.packageZipWithLicense(bundleID, bundleDir, req)
	if err != nil {
		return bundleArtifacts{}, err
	}
	return bundleArtifacts{
		bundleID:    bundleID,
		zipFilename: zipFilename,
		coverPath:   coverPath,
		csvPath:     csvPath,
		tags:        tags,
		description: desc,
	}, nil
}

func (e *Exporter) maybeWriteEtsyCSV(bundleDir string, req ExportRequest, tags []string, desc string) (string, error) {
	if req.Platform != "etsy" {
		return "", nil
	}
	return e.writeEtsyCSV(bundleDir, req, tags, desc)
}

func (e *Exporter) packageZipWithLicense(bundleID, bundleDir string, req ExportRequest) (string, error) {
	licensePath, err := e.writeLicenseFile(bundleDir, req.Title)
	if err != nil {
		return "", fmt.Errorf("writing license file: %w", err)
	}
	zipFilename := bundleID + ".zip"
	zipPath := filepath.Join(bundleDir, zipFilename)
	filesToZip := append([]string{licensePath}, req.SelectedFiles...)
	if err := createZipArchive(zipPath, filesToZip); err != nil {
		return "", fmt.Errorf("creating zip archive: %w", err)
	}
	return zipFilename, nil
}

func buildExportResult(req ExportRequest, art bundleArtifacts) *ExportResult {
	return &ExportResult{
		Platform:    req.Platform,
		BundleName:  art.bundleID,
		ZipFilename: art.zipFilename,
		ZipURL:      bundleAssetURL(art.bundleID, art.zipFilename),
		CoverURL:    optionalAssetURL(art.bundleID, art.coverPath),
		CSVURL:      optionalAssetURL(art.bundleID, art.csvPath),
		ItemCount:   len(req.SelectedFiles),
		Tags:        art.tags,
		Title:       req.Title,
		Description: art.description,
		CreatedAt:   time.Now(),
	}
}

func optionalAssetURL(bundleID, path string) string {
	if path == "" {
		return ""
	}
	return bundleAssetURL(bundleID, filepath.Base(path))
}

func bundleAssetURL(bundleID, filename string) string {
	return fmt.Sprintf("/output/bundles/%s/%s", bundleID, filename)
}

func (e *Exporter) createCoverImage(bundleDir string, images []string, platform string) (string, error) {
	if len(images) == 0 {
		return "", nil
	}
	width, height := e.coverDimensions(platform)
	canvas := newDarkCanvas(width, height)
	if err := renderCoverCollage(canvas, images); err != nil {
		return "", err
	}
	return saveJPEG(filepath.Join(bundleDir, "cover_mockup.jpg"), canvas, cmp.Or(e.cfg.JPEGQuality, 92))
}

func (e *Exporter) coverDimensions(platform string) (width int, height int) {
	if platform == "gumroad" || platform == "shopify" {
		return cmp.Or(e.cfg.WideCoverWidth, 1920), cmp.Or(e.cfg.WideCoverHeight, 1080)
	}
	sq := cmp.Or(e.cfg.SquareCoverSize, 2000)
	return sq, sq
}

func newDarkCanvas(width, height int) *image.RGBA {
	canvas := image.NewRGBA(image.Rect(0, 0, width, height))
	bg := color.RGBA{R: 24, G: 24, B: 28, A: 255}
	draw.Draw(canvas, canvas.Bounds(), &image.Uniform{C: bg}, image.Point{}, draw.Src)
	return canvas
}

func saveJPEG(destPath string, img image.Image, quality int) (string, error) {
	out, err := os.Create(destPath)
	if err != nil {
		return "", err
	}
	defer out.Close()
	return destPath, jpeg.Encode(out, img, &jpeg.Options{Quality: quality})
}

func renderCoverCollage(canvas *image.RGBA, images []string) error {
	count := min(len(images), 4)
	gridCols := 1
	if count > 1 {
		gridCols = 2
	}
	gridRows := (count + gridCols - 1) / gridCols
	bounds := canvas.Bounds()
	cellW := (bounds.Dx() - 80) / gridCols
	cellH := (bounds.Dy() - 80) / gridRows

	for idx := range count {
		rect := cellRect(idx, gridCols, cellW, cellH)
		if err := pasteThumbnail(canvas, images[idx], rect); err != nil {
			return err
		}
	}
	return nil
}

func cellRect(idx, gridCols, cellW, cellH int) image.Rectangle {
	x := 40 + (idx%gridCols)*cellW
	y := 40 + (idx/gridCols)*cellH
	return image.Rect(x, y, x+cellW-20, y+cellH-20)
}

func pasteThumbnail(canvas *image.RGBA, imgPath string, targetRect image.Rectangle) error {
	file, err := os.Open(imgPath)
	if err != nil {
		return err
	}
	defer file.Close()

	src, _, err := image.Decode(file)
	if err != nil {
		return err
	}
	scaleNearestNeighbor(canvas, targetRect, src)
	return nil
}

func scaleNearestNeighbor(dst *image.RGBA, dr image.Rectangle, src image.Image) {
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	dw, dh := dr.Dx(), dr.Dy()

	for y := range dh {
		sy := sb.Min.Y + (y*sh)/dh
		for x := range dw {
			sx := sb.Min.X + (x*sw)/dw
			dst.Set(dr.Min.X+x, dr.Min.Y+y, src.At(sx, sy))
		}
	}
}

func (e *Exporter) generateTags(custom string) []string {
	limit := cmp.Or(e.cfg.MaxTags, 13)
	result := make([]string, 0, limit)

	for raw := range strings.SplitSeq(custom, ",") {
		tag := strings.TrimSpace(raw)
		if tag != "" && len(result) < limit && !hasCaseInsensitive(result, tag) {
			result = append(result, tag)
		}
	}
	for _, fallback := range e.cfg.DefaultTags {
		if len(result) >= limit {
			break
		}
		if !hasCaseInsensitive(result, fallback) {
			result = append(result, fallback)
		}
	}
	return result
}

func hasCaseInsensitive(items []string, candidate string) bool {
	return slices.ContainsFunc(items, func(existing string) bool {
		return strings.EqualFold(existing, candidate)
	})
}

func (e *Exporter) renderDescription(title, platform string, count int) (string, error) {
	vars := templateVars{
		Title:    title,
		Platform: platform,
		Count:    count,
		Date:     time.Now().Format("2006-01-02"),
	}
	return renderTemplateFile(e.cfg.DescriptionTemplatePath, defaultDescriptionText, vars)
}

func (e *Exporter) writeLicenseFile(dir, title string) (string, error) {
	vars := templateVars{
		Title: title,
		Date:  time.Now().Format("2006-01-02"),
	}
	text, err := renderTemplateFile(e.cfg.LicenseTemplatePath, defaultLicenseText, vars)
	if err != nil {
		return "", err
	}
	licPath := filepath.Join(dir, "COMMERCIAL_USE_LICENSE.txt")
	return licPath, os.WriteFile(licPath, []byte(text), 0644)
}

const (
	defaultDescriptionText = "## {{.Title}}\n\nIncludes {{.Count}} high-resolution digital artwork files with commercial license."
	defaultLicenseText     = "COMMERCIAL USE LICENSE\nBundle: {{.Title}}\nDate: {{.Date}}\n"
)

func renderTemplateFile(path, fallback string, vars templateVars) (string, error) {
	src := fallback
	if path != "" {
		if raw, err := os.ReadFile(path); err == nil && len(bytes.TrimSpace(raw)) > 0 {
			src = string(raw)
		}
	}
	tmpl, err := template.New("doc").Parse(src)
	if err != nil {
		return "", fmt.Errorf("parsing template %s: %w", filepath.Base(path), err)
	}
	var buf bytes.Buffer
	if err := tmpl.Execute(&buf, vars); err != nil {
		return "", fmt.Errorf("executing template %s: %w", filepath.Base(path), err)
	}
	return buf.String(), nil
}

func (e *Exporter) writeEtsyCSV(dir string, req ExportRequest, tags []string, desc string) (string, error) {
	csvPath := filepath.Join(dir, "etsy_listing_import.csv")
	file, err := os.Create(csvPath)
	if err != nil {
		return "", err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	headers := []string{"Title", "Description", "Price", "Quantity", "Tags", "Materials", "Who Made It", "Is Supply", "When Made"}
	if err := writer.Write(headers); err != nil {
		return "", err
	}
	if err := writer.Write(e.etsyCSVRow(req, tags, desc)); err != nil {
		return "", err
	}
	writer.Flush()
	return csvPath, writer.Error()
}

func (e *Exporter) etsyCSVRow(req ExportRequest, tags []string, desc string) []string {
	return []string{
		req.Title,
		desc,
		fmt.Sprintf("%.2f", req.Price),
		e.cfg.EtsyQuantity,
		strings.Join(tags, ","),
		e.cfg.EtsyMaterials,
		e.cfg.EtsyWhoMade,
		e.cfg.EtsyIsSupply,
		e.cfg.EtsyWhenMade,
	}
}

func createZipArchive(zipPath string, files []string) error {
	out, err := os.Create(zipPath)
	if err != nil {
		return err
	}
	defer out.Close()

	zw := zip.NewWriter(out)
	for _, file := range files {
		if err := addFileToZip(zw, file); err != nil {
			_ = zw.Close()
			return err
		}
	}
	return zw.Close()
}

func addFileToZip(zw *zip.Writer, filePath string) error {
	info, err := os.Stat(filePath)
	if err != nil || info.IsDir() {
		return err
	}
	f, err := os.Open(filePath)
	if err != nil {
		return err
	}
	defer f.Close()

	header, err := zip.FileInfoHeader(info)
	if err != nil {
		return err
	}
	header.Name = filepath.Base(filePath)
	header.Method = zip.Deflate

	writer, err := zw.CreateHeader(header)
	if err != nil {
		return err
	}
	_, err = io.Copy(writer, f)
	return err
}
