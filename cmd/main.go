package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/bkelceoglu/go-sd/config"
	"github.com/bkelceoglu/go-sd/engine"
	"github.com/bkelceoglu/go-sd/studio"
)

var version = "0.1.0-dev"

type cliFlags struct {
	configPath  string
	port        int
	pythonPath  string
	modelPath   string
	device      string
	stylesDir   string
	showVersion bool
}

func main() {
	flags := parseCLIFlags()
	if flags.showVersion {
		fmt.Printf("go-sd v%s\n", strings.TrimPrefix(version, "v"))
		return
	}

	rootDir, err := os.Getwd()
	if err != nil {
		log.Fatalf("resolving working directory: %v", err)
	}
	settings, err := loadMergedSettings(rootDir, flags)
	if err != nil {
		log.Fatalf("loading configuration: %v", err)
	}
	if err := runStudio(rootDir, settings, flags); err != nil {
		log.Fatalf("[GO-SD] %v", err)
	}
}

func parseCLIFlags() cliFlags {
	var f cliFlags
	flag.StringVar(&f.configPath, "config", filepath.Join("config", "settings.json"), "Path to studio JSON settings file")
	flag.IntVar(&f.port, "port", 0, "HTTP server listening port (overrides config)")
	flag.StringVar(&f.pythonPath, "python", engine.DefaultVenvRelativePath(), "Path to Python executable inside virtual environment")
	flag.StringVar(&f.modelPath, "model", "", "Optional default checkpoint path")
	flag.StringVar(&f.device, "device", "", "Compute device override (xpu, cuda, cpu)")
	flag.StringVar(&f.stylesDir, "styles", "", "Custom style presets directory override")
	flag.BoolVar(&f.showVersion, "version", false, "Print version and exit")
	flag.Parse()
	return f
}

func loadMergedSettings(rootDir string, flags cliFlags) (config.Settings, error) {
	cfgPath := config.ResolvePath(rootDir, flags.configPath)
	settings, err := config.Load(cfgPath)
	if err != nil {
		return settings, err
	}
	applyCLIOverrides(rootDir, &settings, flags)
	return settings, nil
}

func applyCLIOverrides(rootDir string, s *config.Settings, flags cliFlags) {
	if flags.port > 0 {
		s.Server.Port = flags.port
	}
	if flags.device != "" {
		s.Engine.DefaultDevice = flags.device
	}
	if flags.modelPath != "" {
		s.Engine.DefaultModel = flags.modelPath
	}
	if flags.stylesDir != "" {
		s.Paths.StylesDir = flags.stylesDir
	}
	resolveAllPaths(rootDir, s)
}

func resolveAllPaths(rootDir string, s *config.Settings) {
	s.Paths.StylesDir = config.ResolvePath(rootDir, s.Paths.StylesDir)
	s.Paths.NegativesDir = config.ResolvePath(rootDir, s.Paths.NegativesDir)
	s.Paths.WebDir = config.ResolvePath(rootDir, s.Paths.WebDir)
	s.Paths.OutputDir = config.ResolvePath(rootDir, s.Paths.OutputDir)
	s.Paths.SafetensorsDir = config.ResolvePath(rootDir, s.Paths.SafetensorsDir)
	s.Paths.OpenVINODir = config.ResolvePath(rootDir, s.Paths.OpenVINODir)
	s.Paths.IPAdapterDir = config.ResolvePath(rootDir, s.Paths.IPAdapterDir)
	s.Paths.LoraDir = config.ResolvePath(rootDir, s.Paths.LoraDir)
	s.Paths.StyleAnalyzerScript = config.ResolvePath(rootDir, s.Paths.StyleAnalyzerScript)
	s.Paths.StyleTaxonomyPath = config.ResolvePath(rootDir, s.Paths.StyleTaxonomyPath)
	s.Paths.StyleCacheDir = config.ResolvePath(rootDir, s.Paths.StyleCacheDir)
	s.Paths.WorkerScript = config.ResolvePath(rootDir, s.Paths.WorkerScript)
	s.Paths.OpenVINOWorker = config.ResolvePath(rootDir, s.Paths.OpenVINOWorker)
	s.Engine.DefaultModel = config.ResolvePath(rootDir, s.Engine.DefaultModel)
	s.Export.DescriptionTemplatePath = config.ResolvePath(rootDir, s.Export.DescriptionTemplatePath)
	s.Export.LicenseTemplatePath = config.ResolvePath(rootDir, s.Export.LicenseTemplatePath)
}

func runStudio(rootDir string, settings config.Settings, flags cliFlags) error {
	ensureOutputDirs(settings.Paths.OutputDir)
	absPython := config.ResolvePath(rootDir, flags.pythonPath)
	mgr := engine.New(buildEngineConfig(absPython, settings))
	defer mgr.Close()

	srv, err := studio.NewServer(studio.ServerDeps{
		Manager:       mgr,
		Exporter:      studio.NewExporter(settings.Paths.OutputDir, settings.Export),
		Downloader:    studio.NewHFDownloader(settings.Paths.SafetensorsDir, settings.Paths.OpenVINODir, settings.Paths.LoraDir, settings.HuggingFace),
		Civitai:       studio.NewCivitaiClient(settings.Paths.SafetensorsDir, settings.Paths.LoraDir, settings.Civitai),
		Styles:        studio.NewStyleStore(settings.Paths.StylesDir),
		Negatives:     studio.NewNegativeStore(settings.Paths.NegativesDir),
		Loras:         studio.NewLoraStore(settings.Paths.LoraDir),
		ServerCfg:     settings.Server,
		PathsCfg:      settings.Paths,
		IPAdapterCfg:  settings.IPAdapter,
		ControlNetCfg: settings.ControlNet,
	})
	if err != nil {
		return fmt.Errorf("initializing studio server: %w", err)
	}
	logStartupBanner(absPython, settings)
	return serveUntilSignal(srv, settings.Server)
}

func buildEngineConfig(absPython string, s config.Settings) engine.Config {
	return engine.Config{
		PythonPath:         absPython,
		OpenVINOPythonPath: absPython,
		WorkerScript:       s.Paths.WorkerScript,
		OpenVINOWorker:     s.Paths.OpenVINOWorker,
		SafetensorsDir:     s.Paths.SafetensorsDir,
		OpenVINODir:        s.Paths.OpenVINODir,
		ModelPath:          s.Engine.DefaultModel,
		Device:             s.Engine.DefaultDevice,
		OpenVINODevice:     s.Engine.DefaultOpenVINODevice,
		ActiveEngine:       s.Engine.DefaultEngine,
		LoadTimeout:        time.Duration(cmp.Or(s.Engine.LoadTimeoutSec, 120)) * time.Second,
		UnloadTimeout:      time.Duration(cmp.Or(s.Engine.UnloadTimeoutMs, 1500)) * time.Millisecond,
		KillTimeout:        time.Duration(cmp.Or(s.Engine.KillTimeoutMs, 2000)) * time.Millisecond,
	}
}

func ensureOutputDirs(outputDir string) {
	_ = os.MkdirAll(outputDir, 0755)
}

func logStartupBanner(absPython string, s config.Settings) {
	log.Printf("[GO-SD] Python Runtime: %s", absPython)
	log.Printf("[GO-SD] Styles Directory: %s", s.Paths.StylesDir)
	log.Printf("[GO-SD] Default Device: %s (Engine: %s)", s.Engine.DefaultDevice, s.Engine.DefaultEngine)
	log.Printf("[GO-SD READY] Studio active in Standby mode (0 MB VRAM until model load).")
}

func serveUntilSignal(srv *studio.Server, cfg config.Server) error {
	mux := http.NewServeMux()
	srv.RegisterRoutes(mux)
	httpServer := &http.Server{
		Addr:    fmt.Sprintf(":%d", cfg.Port),
		Handler: mux,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("[GO-SD STUDIO] Listening on http://localhost:%d", cfg.Port)
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
	}()
	return waitForShutdown(httpServer, errCh, time.Duration(cfg.ShutdownTimeoutSec)*time.Second)
}

func waitForShutdown(httpServer *http.Server, errCh <-chan error, timeout time.Duration) error {
	stopCh := make(chan os.Signal, 1)
	signal.Notify(stopCh, os.Interrupt, syscall.SIGTERM)

	select {
	case err := <-errCh:
		return fmt.Errorf("http server error: %w", err)
	case <-stopCh:
		log.Println("[GO-SD] Shutting down gracefully...")
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		return httpServer.Shutdown(ctx)
	}
}
