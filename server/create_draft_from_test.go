package server

import (
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// createDraftTestModel creates a GGUF model with a single tensor named after
// the model, so that each model has distinct weights, and returns their digest.
func createDraftTestModel(t *testing.T, name string, req api.CreateRequest) string {
	t.Helper()

	_, digest := createBinFile(t, gguftest.KV{"general.architecture": name}, []*gguftest.Tensor{{
		Name:     name + ".weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{1},
		WriterTo: strings.NewReader("\x00\x00\x00\x00"),
	}})
	req.Model = name
	req.Files = map[string]string{name + ".gguf": digest}
	req.Stream = &stream
	mustCreateModel(t, req)
	return digest
}

func mustCreateModel(t *testing.T, req api.CreateRequest) {
	t.Helper()

	var s Server
	if w := createRequest(t, s.CreateHandler, req); w.Code != http.StatusOK {
		t.Fatalf("create %s: status %d: %s", req.Model, w.Code, w.Body)
	}
}

func layerDigests(t *testing.T, name, mediaType string) []string {
	t.Helper()

	mf, err := manifest.ParseNamedManifest(model.ParseName(name))
	if err != nil {
		t.Fatal(err)
	}
	var digests []string
	for _, layer := range mf.Layers {
		if layer.MediaType == mediaType {
			digests = append(digests, layer.Digest)
		}
	}
	return digests
}

func TestCreateDraftFrom(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	target := createDraftTestModel(t, "target", api.CreateRequest{System: "target system"})
	drafter := createDraftTestModel(t, "drafter", api.CreateRequest{
		System:     "drafter system",
		Template:   "drafter {{ .Prompt }}",
		Parameters: map[string]any{"temperature": 0.1},
	})

	mustCreateModel(t, api.CreateRequest{Model: "combined", From: "target", DraftFrom: "drafter", Stream: &stream})

	if got := layerDigests(t, "combined", "application/vnd.ollama.image.model"); !slices.Equal(got, []string{target}) {
		t.Errorf("model layers = %q, want %q", got, target)
	}
	if got := layerDigests(t, "combined", manifest.MediaTypeImageDraft); !slices.Equal(got, []string{drafter}) {
		t.Errorf("draft layers = %q, want %q", got, drafter)
	}

	created, err := GetModel("combined")
	if err != nil {
		t.Fatal(err)
	}
	if created.System != "target system" {
		t.Errorf("system = %q, want the target's", created.System)
	}
	if _, ok := created.Options["temperature"]; ok {
		t.Errorf("options = %v, want none from the drafter", created.Options)
	}
	if created.Config.Draft == nil || created.Config.Draft.Architecture != "drafter" {
		t.Errorf("draft config = %#v, want drafter architecture", created.Config.Draft)
	}
	if created.Config.ModelFamily != "target" {
		t.Errorf("model family = %q, want target", created.Config.ModelFamily)
	}

	// The referenced model keeps its own weights layer.
	if got := layerDigests(t, "drafter", "application/vnd.ollama.image.model"); !slices.Equal(got, []string{drafter}) {
		t.Errorf("drafter model layers = %q, want %q", got, drafter)
	}
}

func TestCreateDraftFromWithFiles(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	drafter := createDraftTestModel(t, "drafter", api.CreateRequest{})
	createDraftTestModel(t, "combined", api.CreateRequest{DraftFrom: "drafter"})

	if got := layerDigests(t, "combined", manifest.MediaTypeImageDraft); !slices.Equal(got, []string{drafter}) {
		t.Errorf("draft layers = %q, want %q", got, drafter)
	}
}

func TestCreateDraftFromSplitGGUF(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	createDraftTestModel(t, "target", api.CreateRequest{})
	first := createSplitGGUFShard(t, 0, 2, 2, "blk.0.attn_q.weight")
	second := createSplitGGUFShard(t, 1, 2, 2, "blk.1.attn_q.weight")
	mustCreateModel(t, api.CreateRequest{Model: "drafter", Stream: &stream, Files: map[string]string{
		"drafter-00001-of-00002.gguf": first,
		"drafter-00002-of-00002.gguf": second,
	}})

	mustCreateModel(t, api.CreateRequest{Model: "combined", From: "target", DraftFrom: "drafter", Stream: &stream})

	if got, want := layerDigests(t, "combined", manifest.MediaTypeImageDraft), []string{first, second}; !slices.Equal(got, want) {
		t.Errorf("draft layers = %q, want %q", got, want)
	}
	if got := layerDigests(t, "combined", "application/vnd.ollama.image.model"); len(got) != 1 {
		t.Errorf("model layers = %q, want only the target", got)
	}
}

func TestCreateDraftReplacesInheritedDraft(t *testing.T) {
	gin.SetMode(gin.TestMode)

	for _, tt := range []struct {
		name string
		req  func(digest string) api.CreateRequest
	}{
		{name: "reference", req: func(string) api.CreateRequest {
			return api.CreateRequest{DraftFrom: "new"}
		}},
		{name: "file", req: func(digest string) api.CreateRequest {
			return api.CreateRequest{DraftFiles: map[string]string{"new.gguf": digest}}
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())

			old := createDraftTestModel(t, "old", api.CreateRequest{})
			replacement := createDraftTestModel(t, "new", api.CreateRequest{})
			createDraftTestModel(t, "base", api.CreateRequest{DraftFiles: map[string]string{"old.gguf": old}})

			req := tt.req(replacement)
			req.Model, req.From, req.Stream = "combined", "base", &stream
			mustCreateModel(t, req)

			if got := layerDigests(t, "combined", manifest.MediaTypeImageDraft); !slices.Equal(got, []string{replacement}) {
				t.Errorf("draft layers = %q, want only %q", got, replacement)
			}
			if got := readCreatedModelConfig(t, "combined").Draft; got == nil || got.Architecture != "new" {
				t.Errorf("draft config = %#v, want new architecture", got)
			}
		})
	}
}

func TestCreateDraftFromErrors(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	digest := createDraftTestModel(t, "target", api.CreateRequest{})
	createDraftTestModel(t, "drafter", api.CreateRequest{})
	mustCreateModel(t, api.CreateRequest{Model: "target-copy", From: "target", System: "copy", Stream: &stream})
	mustCreateModel(t, api.CreateRequest{Model: "remote", From: "gpt-oss:20b:cloud", Stream: &stream})
	safetensors := createTestBlob(t, []byte("safetensors"))

	for _, tt := range []struct {
		name string
		req  api.CreateRequest
		want error
	}{
		{name: "invalid name", req: api.CreateRequest{From: "target", DraftFrom: "bad name"}, want: errInvalidDraftFrom},
		{name: "cloud model", req: api.CreateRequest{From: "target", DraftFrom: "drafter:cloud"}, want: errDraftFromCloud},
		{name: "local model without weights", req: api.CreateRequest{From: "target", DraftFrom: "remote"}, want: errDraftFromNotGGUF},
		{name: "same model", req: api.CreateRequest{From: "target", DraftFrom: "target"}, want: errDraftFromSameModel},
		{name: "same weights", req: api.CreateRequest{From: "target", DraftFrom: "target-copy"}, want: errDraftFromSameModel},
		{name: "remote target", req: api.CreateRequest{From: "target:cloud", DraftFrom: "drafter"}, want: errRemoteDraftUnsupported},
		{name: "safetensors import", req: api.CreateRequest{Files: map[string]string{"model.safetensors": safetensors}, DraftFrom: "drafter"}, want: errDraftFromSafetensors},
		{name: "draft files", req: api.CreateRequest{From: "target", DraftFrom: "drafter", DraftFiles: map[string]string{"draft.gguf": digest}}, want: errDraftSources},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.req.Model, tt.req.Stream = "combined", &stream

			var s Server
			w := createRequest(t, s.CreateHandler, tt.req)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400: %s", w.Code, w.Body)
			}
			var resp map[string]string
			if err := json.NewDecoder(w.Body).Decode(&resp); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(resp["error"], tt.want.Error()) {
				t.Errorf("error = %q, want %q", resp["error"], tt.want)
			}
		})
	}
}
