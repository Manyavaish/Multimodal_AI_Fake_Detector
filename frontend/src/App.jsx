import { startTransition, useEffect, useMemo, useState } from "react";

const TEXT_API_URL = "/api/analyze";
const IMAGE_API_URL = "/api/analyze-image";
const HISTORY_KEY = "ai-detector-history";

const sampleText = `AI writing detectors are best used as warning systems rather than judges. A lightweight detector can still be useful when it explains what it noticed, such as unusually even sentence rhythm, repeated phrases, or low variation in vocabulary. The goal is not to prove authorship with certainty, but to help a reviewer decide whether a text deserves a closer look before making any serious decision.`;

const signalLabels = {
  lexical_diversity: "Lexical diversity",
  sentence_burstiness: "Sentence burstiness",
  paragraph_burstiness: "Paragraph burstiness",
  repeated_bigram_ratio: "Repeated bigrams",
  repeated_word_ratio: "Repeated words",
  transition_ratio: "Transition words",
  punctuation_density: "Punctuation density",
  average_word_length: "Avg. word length",
  generic_phrase_ratio: "Generic phrases",
  abstract_word_ratio: "Abstract wording",
  personal_marker_ratio: "Personal anchors",
  repeated_sentence_openers: "Repeated openers",
  edge_density: "Edge density",
  blockiness: "Blockiness",
  mean_saturation: "Mean saturation",
  saturation_variation: "Saturation variation",
  brightness_variation: "Brightness variation",
  entropy: "Entropy",
  colorfulness: "Colorfulness",
  symmetry: "Symmetry",
  unique_color_ratio: "Unique colors",
};

function countWords(text) {
  const words = text.trim().match(/\b[\w']+\b/g);
  return words ? words.length : 0;
}

function toneClass(probability) {
  if (probability >= 68) return "tone-bad";
  if (probability >= 43) return "tone-warn";
  return "tone-good";
}

function formatSignalValue(value) {
  return typeof value === "number" ? value.toString() : value;
}

function compactPreview(text) {
  return text.replace(/\s+/g, " ").trim().slice(0, 120);
}

export default function App() {
  const [mode, setMode] = useState("text");
  const [text, setText] = useState(sampleText);
  const [textResult, setTextResult] = useState(null);
  const [imageResult, setImageResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState("");

  const wordCount = useMemo(() => countWords(text), [text]);
  const activeResult = mode === "text" ? textResult : imageResult;
  const verdictClass = activeResult?.ai_probability != null ? toneClass(activeResult.ai_probability) : "";

  useEffect(() => {
    try {
      const saved = localStorage.getItem(HISTORY_KEY);
      if (saved) {
        setHistory(JSON.parse(saved));
      }
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  }, [history]);

  useEffect(() => () => {
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }
  }, [imagePreview]);

  async function analyzeCurrentText() {
    setLoading(true);
    setError("");

    try {
      const response = await fetch(TEXT_API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "The detector could not process the request.");
      }

      startTransition(() => {
        setTextResult(data);
        if (!data.error) {
          setHistory((current) =>
            [
              {
                id: Date.now(),
                type: "text",
                verdict: data.verdict,
                ai_probability: data.ai_probability,
                confidence: data.confidence,
                meta: `${data.word_count} words`,
                preview: compactPreview(text),
              },
              ...current,
            ].slice(0, 8)
          );
        }
      });
    } catch (requestError) {
      setError(requestError.message || "Could not reach the detector backend.");
    } finally {
      setLoading(false);
    }
  }

  async function analyzeCurrentImage() {
    if (!imageFile) {
      setError("Choose an image before running image analysis.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", imageFile);

      const response = await fetch(IMAGE_API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "The image detector could not process the upload.");
      }

      startTransition(() => {
        setImageResult(data);
        if (!data.error) {
          setHistory((current) =>
            [
              {
                id: Date.now(),
                type: "image",
                verdict: data.verdict,
                ai_probability: data.ai_probability,
                confidence: data.confidence,
                meta: `${data.width}x${data.height}`,
                preview: data.filename || "Uploaded image",
              },
              ...current,
            ].slice(0, 8)
          );
        }
      });
    } catch (requestError) {
      setError(requestError.message || "Could not reach the image detector backend.");
    } finally {
      setLoading(false);
    }
  }

  function handleImageSelect(event) {
    const file = event.target.files?.[0];
    setImageResult(null);
    if (!file) {
      setImageFile(null);
      setImagePreview("");
      return;
    }

    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }

    setImageFile(file);
    setImagePreview(URL.createObjectURL(file));
  }

  function resetCurrentMode() {
    setError("");
    if (mode === "text") {
      setText("");
      setTextResult(null);
      return;
    }
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }
    setImageFile(null);
    setImagePreview("");
    setImageResult(null);
  }

  return (
    <div className="app-shell">
      <div className="bg-orb bg-orb-left" />
      <div className="bg-orb bg-orb-right" />

      <main className="page">
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow">Multimodal AI Fake Detection System</p>
            <h1>Multimodal AI Fake Detection System</h1>
            <p className="hero-text">
              This interface runs two low-resource detectors locally: a hybrid
              text system with heuristics plus TF-IDF logistic regression, and an
              explainable image analyzer based on fast visual statistics.
            </p>
            <div className="hero-ribbon">
              <span>Hybrid text engine</span>
              <span>Heuristic image engine</span>
              <span>Runs fully local</span>
            </div>

            <div className="hero-metrics">
              <div className="metric-card">
                <span className="metric-label">Runs locally</span>
                <strong>FastAPI + React</strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Best for</span>
                <strong>Weak laptops</strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Active mode</span>
                <strong>{mode === "text" ? `${wordCount} words` : imageFile ? imageFile.name : "Image upload"}</strong>
              </div>
            </div>
          </div>

          <div className="hero-note glass-card">
            <p className="panel-label">Workflow</p>
            <ol className="steps">
              <li>Choose text or image mode.</li>
              <li>Upload content or use the sample text.</li>
              <li>Review the verdict, confidence, and signal breakdown.</li>
            </ol>
            <div className="confidence-band">
              <span>Detector style</span>
              <strong>Low-resource, explainable signals</strong>
            </div>
            <div className="hero-note-grid">
              <div>
                <span className="mini-label">Text</span>
                <strong>Heuristic + ML blend</strong>
              </div>
              <div>
                <span className="mini-label">Image</span>
                <strong>Visual signal scoring</strong>
              </div>
            </div>
          </div>
        </section>

        <section className="mode-switch">
          <button
            type="button"
            className={`mode-chip ${mode === "text" ? "mode-chip-active" : ""}`}
            onClick={() => {
              setMode("text");
              setError("");
            }}
          >
            Text detector
          </button>
          <button
            type="button"
            className={`mode-chip ${mode === "image" ? "mode-chip-active" : ""}`}
            onClick={() => {
              setMode("image");
              setError("");
            }}
          >
            Image detector
          </button>
        </section>

        <section className="workspace">
          <div className="glass-card composer">
            <div className="panel-kicker">
              <span>{mode === "text" ? "Text workspace" : "Image workspace"}</span>
              <span>{mode === "text" ? "Paste, test, compare" : "Upload, preview, inspect"}</span>
            </div>
            {mode === "text" ? (
              <>
                <div className="section-head">
                  <div>
                    <p className="panel-label">Text input</p>
                    <h2>Paste the text you want to inspect</h2>
                  </div>
                  <button type="button" className="ghost-button" onClick={() => setText(sampleText)}>
                    Load sample
                  </button>
                </div>

                <textarea
                  className="text-input"
                  value={text}
                  onChange={(event) => setText(event.target.value)}
                  placeholder="Paste at least 30 words here..."
                />

                <div className="composer-footer">
                  <div className="status-row">
                    <span>{wordCount} words</span>
                    <span>API: {TEXT_API_URL}</span>
                  </div>

                  <div className="action-row">
                    <button type="button" className="secondary-button" onClick={resetCurrentMode}>
                      Clear
                    </button>
                    <button type="button" className="primary-button" onClick={analyzeCurrentText} disabled={loading}>
                      {loading ? "Analyzing..." : "Analyze text"}
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="section-head">
                  <div>
                    <p className="panel-label">Image input</p>
                    <h2>Upload an image to inspect</h2>
                  </div>
                </div>

                <label className="upload-zone">
                  <input type="file" accept="image/*" onChange={handleImageSelect} />
                  <span>{imageFile ? imageFile.name : "Choose an image file"}</span>
                  <small>Supports common image formats and runs fully locally.</small>
                </label>

                {imagePreview ? (
                  <div className="image-preview-card">
                    <img src={imagePreview} alt="Selected preview" className="image-preview" />
                  </div>
                ) : (
                  <div className="image-placeholder">
                    Upload an image to preview it before running the detector.
                  </div>
                )}

                <div className="composer-footer">
                  <div className="status-row">
                    <span>{imageFile ? "1 image ready" : "No image selected"}</span>
                    <span>API: {IMAGE_API_URL}</span>
                  </div>

                  <div className="action-row">
                    <button type="button" className="secondary-button" onClick={resetCurrentMode}>
                      Clear
                    </button>
                    <button type="button" className="primary-button" onClick={analyzeCurrentImage} disabled={loading}>
                      {loading ? "Analyzing..." : "Analyze image"}
                    </button>
                  </div>
                </div>
              </>
            )}

            {error ? <p className="error-banner">{error}</p> : null}
          </div>

          <div className="results-column">
            <div className="glass-card overview-card">
              <div className="panel-kicker">
                <span>Result board</span>
                <span>{mode === "text" ? "Final score + model split" : "Final score + visual cues"}</span>
              </div>
              <p className="panel-label">Overview</p>
              {activeResult?.error ? (
                <div className="empty-state">
                  <h3>Needs more input</h3>
                  <p>{activeResult.error}</p>
                </div>
              ) : activeResult ? (
                <>
                  <h2 className={`verdict ${verdictClass}`}>{activeResult.verdict}</h2>
                  <div className="probability-meter" aria-hidden="true">
                    <div
                      className={`probability-fill ${verdictClass}`}
                      style={{ width: `${activeResult.ai_probability}%` }}
                    />
                  </div>
                  <div className="score-row">
                    <div>
                      <span className="score-label">Final AI probability</span>
                      <strong>{activeResult.ai_probability}%</strong>
                    </div>
                    <div>
                      <span className="score-label">Confidence</span>
                      <strong>{activeResult.confidence}%</strong>
                    </div>
                  </div>
                  {mode === "text" ? (
                    <div className="mini-score-grid">
                      <div className="mini-score-card">
                        <span className="score-label">Heuristic</span>
                        <strong>{activeResult.heuristic_probability}%</strong>
                      </div>
                      <div className="mini-score-card">
                        <span className="score-label">ML model</span>
                        <strong>
                          {activeResult.ml_probability != null ? `${activeResult.ml_probability}%` : "Not trained"}
                        </strong>
                      </div>
                    </div>
                  ) : (
                    <div className="mini-score-grid">
                      <div className="mini-score-card">
                        <span className="score-label">Detector</span>
                        <strong>{activeResult.model_status}</strong>
                      </div>
                      <div className="mini-score-card">
                        <span className="score-label">Image size</span>
                        <strong>{activeResult.width}x{activeResult.height}</strong>
                      </div>
                    </div>
                  )}
                  <p className="overview-copy">
                    {mode === "text"
                      ? `${activeResult.word_count} words across ${activeResult.sentence_count} sentences. Model status: ${activeResult.model_status}.`
                      : `${activeResult.filename || "Uploaded image"} analyzed with lightweight visual heuristics.`}
                  </p>
                </>
              ) : (
                <div className="empty-state">
                  <h3>No analysis yet</h3>
                  <p>Run the detector to see verdicts, explanations, and signal values.</p>
                </div>
              )}
            </div>

            <div className="glass-card">
              <p className="panel-label">Explanation</p>
              {activeResult?.explanation?.length ? (
                <ul className="insight-list">
                  {activeResult.explanation.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              ) : (
                <p className="muted-copy">The detector will explain its reasoning here.</p>
              )}
            </div>

            <div className="glass-card">
              <p className="panel-label">Signals</p>
              {activeResult?.signals ? (
                <div className="signal-grid">
                  {Object.entries(activeResult.signals).map(([key, value]) => (
                    <div className="signal-card" key={key}>
                      <span>{signalLabels[key] || key}</span>
                      <strong>{formatSignalValue(value)}</strong>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="muted-copy">Signal values appear after a successful analysis.</p>
              )}
            </div>

            <div className="glass-card">
              <div className="section-head compact-head">
                <div>
                  <p className="panel-label">Recent checks</p>
                  <h2>Local history</h2>
                </div>
                <button type="button" className="ghost-button" onClick={() => setHistory([])}>
                  Clear history
                </button>
              </div>
              {history.length ? (
                <div className="history-list">
                  {history.map((item) => (
                    <button
                      type="button"
                      key={item.id}
                      className="history-item"
                      onClick={() => {
                        setMode(item.type);
                        if (item.type === "text") {
                          setText(item.preview);
                        }
                      }}
                    >
                      <div className="history-top">
                        <strong className={toneClass(item.ai_probability)}>{item.verdict}</strong>
                        <span>{item.ai_probability}%</span>
                      </div>
                      <p>{item.preview}</p>
                      <div className="history-meta">
                        <span>{item.type}</span>
                        <span>{item.meta}</span>
                        <span>{item.confidence}% confidence</span>
                      </div>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="muted-copy">Your last few text and image analyses will be stored in this browser.</p>
              )}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
