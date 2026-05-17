// frontend/src/App.jsx
import { useState, useRef, useEffect, useCallback } from "react";

const API = "http://localhost:8000";

const RISK_CONFIG = {
  HIGH:     { color: "#ef4444", bg: "#fef2f2", border: "#fca5a5", icon: "⚠️", label: "High Risk" },
  MODERATE: { color: "#f59e0b", bg: "#fffbeb", border: "#fcd34d", icon: "🔶", label: "Moderate Risk" },
  LOW:      { color: "#22c55e", bg: "#f0fdf4", border: "#86efac", icon: "✅", label: "Low Risk" },
};

const DISEASE_COLORS = {
  mel: "#ef4444", bcc: "#f97316", akiec: "#eab308",
  bkl: "#22c55e", df: "#3b82f6", nv: "#8b5cf6", vasc: "#ec4899",
};

// ── API helpers ────────────────────────────────────────────────────────────

async function predictBase64(b64, userId) {
  const res = await fetch(`${API}/predict/base64`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_data: b64, user_id: userId }),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

async function chatMessage(message, userId) {
  const res = await fetch(`${API}/chatbot/message`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, user_id: userId }),
  });
  if (!res.ok) throw new Error("Chatbot error");
  return res.json();
}

async function fetchHistory(userId) {
  const res = await fetch(`${API}/history/${userId}`);
  if (!res.ok) return [];
  const data = await res.json();
  return data.history || [];
}

// ── Sub-components ─────────────────────────────────────────────────────────

function Spinner() {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12, color: "#6b7280" }}>
      <div style={{
        width: 22, height: 22, border: "3px solid #e5e7eb",
        borderTop: "3px solid #2563eb", borderRadius: "50%",
        animation: "spin 0.8s linear infinite",
      }} />
      <span style={{ fontSize: 14 }}>Analysing image…</span>
    </div>
  );
}

function ConfidenceBar({ name, value, color }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
        <span style={{ fontSize: 12, fontWeight: 500, color: "#374151", fontFamily: "monospace" }}>{name}</span>
        <span style={{ fontSize: 12, color: "#6b7280" }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div style={{ background: "#f3f4f6", borderRadius: 999, height: 7, overflow: "hidden" }}>
        <div style={{
          width: `${value * 100}%`, height: "100%",
          background: color || "#2563eb",
          borderRadius: 999,
          transition: "width 0.8s cubic-bezier(0.4,0,0.2,1)",
        }} />
      </div>
    </div>
  );
}

function PredictionResult({ result }) {
  if (!result) return null;
  const risk = RISK_CONFIG[result.risk_level] || RISK_CONFIG.LOW;

  return (
    <div style={{
      background: "#fff", borderRadius: 16, padding: 24,
      boxShadow: "0 4px 24px rgba(0,0,0,0.08)", border: "1px solid #f3f4f6",
      animation: "fadeUp 0.4s ease",
    }}>
      {/* Risk badge */}
      <div style={{
        display: "inline-flex", alignItems: "center", gap: 8,
        background: risk.bg, border: `1px solid ${risk.border}`,
        borderRadius: 999, padding: "6px 14px", marginBottom: 16,
      }}>
        <span>{risk.icon}</span>
        <span style={{ color: risk.color, fontWeight: 700, fontSize: 13 }}>{risk.label}</span>
      </div>

      {/* Main prediction */}
      <div style={{ marginBottom: 20 }}>
        <div style={{ fontSize: 13, color: "#9ca3af", marginBottom: 4 }}>Predicted Condition</div>
        <div style={{ fontSize: 22, fontWeight: 800, color: "#111827", letterSpacing: -0.5 }}>
          {result.class_full}
        </div>
        <div style={{
          fontSize: 12, color: "#6b7280", fontFamily: "monospace",
          background: "#f9fafb", display: "inline-block",
          padding: "2px 8px", borderRadius: 6, marginTop: 4,
        }}>
          {result.class_code.toUpperCase()} · {(result.confidence * 100).toFixed(1)}% confidence
        </div>
      </div>

      {/* Confidence bars */}
      <div style={{ marginBottom: 16 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: "#6b7280", marginBottom: 10, textTransform: "uppercase", letterSpacing: 1 }}>
          All Probabilities
        </div>
        {Object.entries(result.all_confidences)
          .sort(([, a], [, b]) => b - a)
          .map(([cls, val]) => (
            <ConfidenceBar key={cls} name={cls} value={val} color={DISEASE_COLORS[cls]} />
          ))}
      </div>

      {/* Footer */}
      <div style={{ fontSize: 11, color: "#9ca3af", borderTop: "1px solid #f3f4f6", paddingTop: 12 }}>
        Inference: {result.inference_ms}ms · Threshold: {result.threshold_used ?? "—"}
        {result.risk_level === "HIGH" && (
          <div style={{ marginTop: 8, color: "#ef4444", fontWeight: 600, fontSize: 12 }}>
            ⚕ Please consult a dermatologist immediately.
          </div>
        )}
      </div>
    </div>
  );
}

function ImageUploader({ onPredict }) {
  const [preview, setPreview]   = useState(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading]   = useState(false);
  const fileRef = useRef();

  const handleFile = useCallback((file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target.result);
    reader.readAsDataURL(file);
  }, []);

  const handlePredict = async () => {
    if (!preview) return;
    setLoading(true);
    try {
      await onPredict(preview);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      {/* Drop zone */}
      <div
        onClick={() => fileRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files[0]);
        }}
        style={{
          border: `2px dashed ${dragging ? "#2563eb" : "#d1d5db"}`,
          borderRadius: 16, padding: 32,
          textAlign: "center", cursor: "pointer",
          background: dragging ? "#eff6ff" : "#fafafa",
          transition: "all 0.2s",
          marginBottom: 16,
          position: "relative", overflow: "hidden",
        }}
      >
        {preview ? (
          <img
            src={preview} alt="preview"
            style={{ maxHeight: 260, borderRadius: 12, objectFit: "contain", maxWidth: "100%" }}
          />
        ) : (
          <div>
            <div style={{ fontSize: 48, marginBottom: 12 }}>🔬</div>
            <div style={{ fontWeight: 600, color: "#374151", marginBottom: 4 }}>
              Drop dermoscopy image here
            </div>
            <div style={{ fontSize: 13, color: "#9ca3af" }}>or click to browse · JPEG, PNG</div>
          </div>
        )}
        <input
          ref={fileRef} type="file" accept="image/*" style={{ display: "none" }}
          onChange={(e) => handleFile(e.target.files[0])}
        />
      </div>

      {/* Buttons */}
      <div style={{ display: "flex", gap: 10 }}>
        <button
          onClick={handlePredict} disabled={!preview || loading}
          style={{
            flex: 1, padding: "13px 0", borderRadius: 12, border: "none",
            background: preview && !loading ? "#2563eb" : "#e5e7eb",
            color: preview && !loading ? "#fff" : "#9ca3af",
            fontWeight: 700, fontSize: 15, cursor: preview && !loading ? "pointer" : "not-allowed",
            transition: "all 0.2s",
          }}
        >
          {loading ? "Analysing…" : "🔍 Predict"}
        </button>
        {preview && (
          <button
            onClick={() => setPreview(null)}
            style={{
              padding: "13px 18px", borderRadius: 12,
              border: "1px solid #e5e7eb", background: "#fff",
              color: "#6b7280", cursor: "pointer", fontSize: 14,
            }}
          >
            Clear
          </button>
        )}
      </div>
    </div>
  );
}

function VoiceInput({ onTranscript }) {
  const [listening, setListening] = useState(false);
  const [supported]               = useState("webkitSpeechRecognition" in window || "SpeechRecognition" in window);
  const recogRef = useRef(null);

  const toggleListening = () => {
    if (!supported) return;
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (listening) {
      recogRef.current?.stop();
      setListening(false);
      return;
    }

    const r = new SpeechRecognition();
    r.lang            = "en-US";
    r.interimResults  = false;
    r.maxAlternatives = 1;
    r.onresult = (e) => {
      const transcript = e.results[0][0].transcript;
      onTranscript(transcript);
    };
    r.onend = () => setListening(false);
    r.start();
    recogRef.current = r;
    setListening(true);
  };

  if (!supported) return null;

  return (
    <button
      onClick={toggleListening}
      title="Voice command"
      style={{
        padding: "10px 16px", borderRadius: 12,
        border: `1.5px solid ${listening ? "#ef4444" : "#d1d5db"}`,
        background: listening ? "#fef2f2" : "#fff",
        color: listening ? "#ef4444" : "#6b7280",
        cursor: "pointer", fontSize: 18,
        display: "flex", alignItems: "center", gap: 8,
        transition: "all 0.2s",
      }}
    >
      {listening ? "🛑" : "🎤"}
      <span style={{ fontSize: 13, fontWeight: 500 }}>
        {listening ? "Listening…" : "Voice"}
      </span>
    </button>
  );
}

function Chatbot({ userId }) {
  const [open, setOpen]     = useState(false);
  const [msgs, setMsgs]     = useState([
    { role: "bot", text: "Hi! I can answer questions about skin conditions detected. Ask me anything." },
  ]);
  const [input, setInput]   = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef();

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [msgs]);

  const send = async () => {
    if (!input.trim() || loading) return;
    const userMsg = input.trim();
    setInput("");
    setMsgs(m => [...m, { role: "user", text: userMsg }]);
    setLoading(true);
    try {
      const data = await chatMessage(userMsg, userId);
      setMsgs(m => [...m, { role: "bot", text: data.response }]);
    } catch {
      setMsgs(m => [...m, { role: "bot", text: "Sorry, I'm having trouble connecting. Please try again." }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      {/* Floating button */}
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          position: "fixed", bottom: 28, right: 28, zIndex: 1000,
          width: 56, height: 56, borderRadius: "50%",
          background: "#2563eb", color: "#fff",
          border: "none", cursor: "pointer",
          fontSize: 24, boxShadow: "0 8px 32px rgba(37,99,235,0.4)",
          display: "flex", alignItems: "center", justifyContent: "center",
          transition: "transform 0.2s",
        }}
        title="Chat support"
      >
        {open ? "✕" : "💬"}
      </button>

      {/* Chat window */}
      {open && (
        <div style={{
          position: "fixed", bottom: 96, right: 28, zIndex: 999,
          width: 340, maxHeight: 480,
          background: "#fff", borderRadius: 20,
          boxShadow: "0 16px 64px rgba(0,0,0,0.16)",
          border: "1px solid #f3f4f6",
          display: "flex", flexDirection: "column",
          animation: "fadeUp 0.25s ease",
        }}>
          {/* Header */}
          <div style={{
            padding: "16px 20px", borderBottom: "1px solid #f3f4f6",
            background: "#2563eb", borderRadius: "20px 20px 0 0",
          }}>
            <div style={{ color: "#fff", fontWeight: 700, fontSize: 15 }}>🩺 Dermatronix Assistant</div>
            <div style={{ color: "#bfdbfe", fontSize: 12 }}>Ask about your diagnosis</div>
          </div>

          {/* Messages */}
          <div style={{ flex: 1, overflowY: "auto", padding: 16, display: "flex", flexDirection: "column", gap: 10 }}>
            {msgs.map((m, i) => (
              <div key={i} style={{
                alignSelf: m.role === "user" ? "flex-end" : "flex-start",
                background: m.role === "user" ? "#2563eb" : "#f3f4f6",
                color: m.role === "user" ? "#fff" : "#111827",
                padding: "10px 14px", borderRadius: 14,
                fontSize: 13, maxWidth: "85%", lineHeight: 1.5,
              }}>
                {m.text}
              </div>
            ))}
            {loading && (
              <div style={{ alignSelf: "flex-start", color: "#9ca3af", fontSize: 13 }}>Typing…</div>
            )}
            <div ref={bottomRef} />
          </div>

          {/* Input */}
          <div style={{
            padding: "12px 16px", borderTop: "1px solid #f3f4f6",
            display: "flex", gap: 8,
          }}>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => e.key === "Enter" && send()}
              placeholder="Ask about your diagnosis…"
              style={{
                flex: 1, border: "1px solid #e5e7eb", borderRadius: 10,
                padding: "9px 12px", fontSize: 13, outline: "none",
              }}
            />
            <button
              onClick={send} disabled={!input.trim() || loading}
              style={{
                background: "#2563eb", color: "#fff", border: "none",
                borderRadius: 10, padding: "9px 16px",
                cursor: input.trim() ? "pointer" : "not-allowed",
                fontSize: 14, fontWeight: 600,
              }}
            >
              Send
            </button>
          </div>
        </div>
      )}
    </>
  );
}

function HistoryPanel({ userId }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen]       = useState(false);

  const load = async () => {
    setLoading(true);
    try {
      const h = await fetchHistory(userId);
      setHistory(h);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { if (open && userId) load(); }, [open, userId]);

  return (
    <div>
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          background: "transparent", border: "1.5px solid #e5e7eb",
          borderRadius: 10, padding: "9px 16px",
          color: "#374151", cursor: "pointer", fontSize: 13, fontWeight: 600,
        }}
      >
        📋 History
      </button>
      {open && (
        <div style={{
          marginTop: 12, background: "#fff", borderRadius: 16,
          border: "1px solid #f3f4f6", boxShadow: "0 4px 24px rgba(0,0,0,0.06)",
          maxHeight: 300, overflowY: "auto", padding: 16,
        }}>
          <div style={{ fontWeight: 700, marginBottom: 12, color: "#111827" }}>Past Predictions</div>
          {loading && <div style={{ color: "#9ca3af", fontSize: 13 }}>Loading…</div>}
          {!loading && history.length === 0 && (
            <div style={{ color: "#9ca3af", fontSize: 13 }}>No history yet.</div>
          )}
          {history.map((h, i) => {
            const risk = RISK_CONFIG[h.risk_level] || RISK_CONFIG.LOW;
            return (
              <div key={i} style={{
                padding: "10px 14px", borderRadius: 10,
                background: "#f9fafb", marginBottom: 8,
                display: "flex", justifyContent: "space-between", alignItems: "center",
              }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 13, color: "#111827" }}>{h.class_full}</div>
                  <div style={{ fontSize: 11, color: "#9ca3af" }}>
                    {h.confidence ? `${(h.confidence * 100).toFixed(1)}% confidence` : ""}
                    {h.created_at ? ` · ${new Date(h.created_at).toLocaleDateString()}` : ""}
                  </div>
                </div>
                <span style={{
                  fontSize: 11, fontWeight: 700, color: risk.color,
                  background: risk.bg, padding: "3px 10px", borderRadius: 999,
                }}>
                  {h.risk_level}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ── Main App ───────────────────────────────────────────────────────────────

export default function App() {
  const [result, setResult]     = useState(null);
  const [error, setError]       = useState(null);
  const [loading, setLoading]   = useState(false);
  const [userId]                = useState("demo-user");   // Replace with auth userId

  const handlePredict = async (base64Image) => {
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const res = await predictBase64(base64Image, userId);
      setResult(res);
    } catch (e) {
      setError("Prediction failed. Ensure the backend is running at localhost:8000.");
    } finally {
      setLoading(false);
    }
  };

  // Voice command: "predict" or "analyse" triggers prediction from voice
  const handleVoiceTranscript = (text) => {
    console.log("Voice:", text);
    // Could route: "what is melanoma" → chatbot, "analyse" → trigger predict
  };

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Plus Jakarta Sans', sans-serif; background: #f8fafc; color: #111827; }
        @keyframes spin { to { transform: rotate(360deg); } }
        @keyframes fadeUp {
          from { opacity: 0; transform: translateY(12px); }
          to   { opacity: 1; transform: translateY(0); }
        }
      `}</style>

      {/* Navbar */}
      <nav style={{
        background: "#fff", borderBottom: "1px solid #f3f4f6",
        padding: "14px 24px",
        display: "flex", alignItems: "center", justifyContent: "space-between",
        position: "sticky", top: 0, zIndex: 100,
        boxShadow: "0 1px 8px rgba(0,0,0,0.04)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ fontSize: 24 }}>🔬</span>
          <span style={{ fontWeight: 800, fontSize: 18, letterSpacing: -0.5 }}>
            Dermatro<span style={{ color: "#2563eb" }}>nix</span>
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <HistoryPanel userId={userId} />
          <VoiceInput onTranscript={handleVoiceTranscript} />
        </div>
      </nav>

      {/* Main layout */}
      <div style={{
        maxWidth: 1100, margin: "0 auto", padding: "36px 20px",
        display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24,
      }}>
        {/* Left: Upload */}
        <div>
          <div style={{ marginBottom: 24 }}>
            <h1 style={{ fontSize: 30, fontWeight: 800, letterSpacing: -1, marginBottom: 6 }}>
              Skin Disease Detection
            </h1>
            <p style={{ color: "#6b7280", fontSize: 15, lineHeight: 1.6 }}>
              Upload a dermoscopy image. The AI will classify the lesion and flag
              malignant conditions with a lowered confidence threshold for safety.
            </p>
          </div>

          <ImageUploader onPredict={handlePredict} />

          {/* Disclaimer */}
          <div style={{
            marginTop: 16, padding: 14, borderRadius: 12,
            background: "#fffbeb", border: "1px solid #fde68a",
            fontSize: 12, color: "#92400e", lineHeight: 1.6,
          }}>
            ⚕ <strong>Medical disclaimer:</strong> This tool is for educational
            purposes only and does not constitute medical advice. Always consult
            a qualified dermatologist for diagnosis and treatment.
          </div>
        </div>

        {/* Right: Result */}
        <div>
          {loading && (
            <div style={{
              background: "#fff", borderRadius: 16, padding: 32,
              boxShadow: "0 4px 24px rgba(0,0,0,0.08)",
              display: "flex", justifyContent: "center",
            }}>
              <Spinner />
            </div>
          )}

          {error && !loading && (
            <div style={{
              background: "#fef2f2", border: "1px solid #fca5a5",
              borderRadius: 16, padding: 20, color: "#dc2626", fontSize: 14,
            }}>
              ❌ {error}
            </div>
          )}

          {result && !loading && <PredictionResult result={result} />}

          {!result && !loading && !error && (
            <div style={{
              background: "#fff", borderRadius: 16, padding: 40,
              boxShadow: "0 4px 24px rgba(0,0,0,0.06)",
              textAlign: "center", color: "#9ca3af",
            }}>
              <div style={{ fontSize: 56, marginBottom: 16 }}>🩺</div>
              <div style={{ fontWeight: 600, color: "#374151", marginBottom: 8 }}>
                No prediction yet
              </div>
              <div style={{ fontSize: 13 }}>Upload an image and click Predict to see results.</div>
            </div>
          )}
        </div>
      </div>

      {/* Chatbot (floating) */}
      <Chatbot userId={userId} />
    </>
  );
}
