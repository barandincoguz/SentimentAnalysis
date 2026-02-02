"use client";

import { useState, useRef } from "react";
import axios from "axios";
import Papa from "papaparse";
import {
  Loader2,
  Sparkles,
  Zap,
  BarChart3,
  TrendingUp,
  RefreshCw,
  Layers,
  FileText,
  Upload,
  FileSpreadsheet,
} from "lucide-react";

import StarRating from "@/components/StarRating";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Alert, AlertDescription } from "@/components/ui/alert";

// --- TYPES ---
interface Aspect {
  aspect: string;
  sentiment: "positive" | "negative" | "neutral";
}

interface ReviewResponse {
  rating: number;
  aspects: Aspect[];
  latency_seconds: number;
  method: string;
  original_text?: string;
}

interface BatchReviewResponse {
  results: ReviewResponse[];
  total_latency: number;
}

// --- SAMPLE DATA ---
const SAMPLE_REVIEWS = [
  {
    label: "😍 Perfect Product",
    text: "Absolutely in love with this! The battery life is insane, lasts me two days. Screen is crisp. Only downside is the slow charging.",
  },
  {
    label: "😡 Terrible Service",
    text: "Worst experience ever. It arrived broken, and customer support was rude and unhelpful. Don't buy this garbage.",
  },
  {
    label: "🤔 Mixed Feelings",
    text: "Great build quality and design, but the software is buggy and lags frequently. Good for the price though.",
  },
];

const BATCH_SAMPLE = `The camera is amazing but battery dies fast.
Delivery was super slow, hated it.
Perfect product, highly recommended!
Good value for money but the screen is dim.`;

export default function Home() {
  // STATE
  const [mode, setMode] = useState<"single" | "batch">("single");
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // File Upload State
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Single Result State
  const [singleResult, setSingleResult] = useState<ReviewResponse | null>(null);

  // Batch Result State
  const [batchResults, setBatchResults] = useState<ReviewResponse[]>([]);
  const [batchStats, setBatchStats] = useState({ avgRating: 0, totalTime: 0 });

  // --- HANDLERS ---

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    // PapaParse ile profesyonel okuma
    Papa.parse(file, {
      header: true, // Sütun başlıklarını tanı (örn: "review_text")
      skipEmptyLines: true,
      complete: (results) => {
        // Hataları kontrol et (kritik olmayanları yoksayıyoruz)
        if (results.errors.length > 0) {
          console.warn("CSV Errors:", results.errors);
        }

        const rows = results.data as Record<string, string>[];

        // CSV boşsa dön
        if (rows.length === 0) {
          setError("CSV file is empty or could not be parsed.");
          return;
        }

        // 3. DOĞRU SÜTUNU BUL (Akıllı Algılama)
        // Kullanıcı "text", "review", "comment", "body" gibi başlıklar kullanmış olabilir.
        const keys = Object.keys(rows[0]);
        const textKey =
          keys.find(
            (k) =>
              k.toLowerCase().includes("text") ||
              k.toLowerCase().includes("review") ||
              k.toLowerCase().includes("comment") ||
              k.toLowerCase().includes("body"),
          ) || keys[0]; // Bulamazsa ilk sütunu al

        // Sadece metinleri çek ve birleştir
        const extractedTexts = rows
          .map((row) => row[textKey])
          .filter((t) => t && t.trim().length > 0) // Boşları at
          .join("\n"); // Textarea için birleştir

        setText(extractedTexts);
        setError(null);
      },
      error: (error) => {
        setError(`Failed to parse CSV: ${error.message}`);
      },
    });

    // Input'u sıfırla ki aynı dosyayı tekrar seçebilelim
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleAnalyze = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);

    try {
      if (mode === "single") {
        // --- SINGLE MODE ---
        setSingleResult(null);
        const response = await axios.post<ReviewResponse>(
          "http://localhost:8000/analyze",
          { text: text },
        );
        setSingleResult(response.data);
      } else {
        // --- BATCH MODE ---
        setBatchResults([]);

        const reviews = text
          .split("\n")
          .filter((line) => line.trim().length > 0);

        if (reviews.length === 0) {
          setError("Please enter at least one review.");
          setLoading(false);
          return;
        }

        const response = await axios.post<BatchReviewResponse>(
          "http://localhost:8000/analyze/batch",
          { reviews: reviews },
        );

        const enrichedResults = response.data.results.map((res, idx) => ({
          ...res,
          original_text: reviews[idx],
        }));

        const validRatings = enrichedResults.filter((r) => r.rating > 0);
        const avg =
          validRatings.reduce((acc, curr) => acc + curr.rating, 0) /
          (validRatings.length || 1);

        setBatchResults(enrichedResults);
        setBatchStats({
          avgRating: avg,
          totalTime: response.data.total_latency,
        });
      }
    } catch (err) {
      console.error(err);
      setError("Analysis engine is offline or rejected the request.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-50 relative overflow-hidden font-sans text-slate-900 flex items-center justify-center p-4">
      {/* --- BACKGROUND FX --- */}
      <div className="absolute top-0 -left-4 w-72 h-72 bg-purple-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-blob"></div>
      <div className="absolute top-0 -right-4 w-72 h-72 bg-indigo-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-blob animation-delay-2000"></div>
      <div className="absolute -bottom-8 left-20 w-72 h-72 bg-pink-300 rounded-full mix-blend-multiply filter blur-xl opacity-70 animate-blob animation-delay-4000"></div>
      <div className="absolute inset-0 bg-grid-slate-100 [mask-image:linear-gradient(0deg,white,rgba(255,255,255,0.6))] -z-10" />

      {/* --- MAIN CARD --- */}
      <div className="w-full max-w-7xl relative bg-white/80 backdrop-blur-xl border border-white/20 rounded-[2.5rem] shadow-2xl flex flex-col md:flex-row overflow-hidden z-10 min-h-[600px]">
        {/* === LEFT PANEL: INPUT === */}
        <div className="w-full md:w-[50%] p-8 md:p-10 flex flex-col relative border-b md:border-b-0 md:border-r border-slate-100">
          {/* Header */}
          <div className="mb-6">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <div className="bg-indigo-600 text-white p-1.5 rounded-lg shadow-lg shadow-indigo-500/30">
                  <Sparkles size={18} fill="currentColor" />
                </div>
                <span className="font-bold text-xl tracking-tight text-slate-800">
                  ReviewMind
                </span>
              </div>

              {/* Mode Switcher */}
              <div className="flex bg-slate-100 p-1 rounded-lg">
                <button
                  onClick={() => {
                    setMode("single");
                    setText("");
                    setError(null);
                  }}
                  className={`flex items-center gap-2 px-3 py-1.5 text-xs font-semibold rounded-md transition-all ${mode === "single" ? "bg-white text-indigo-600 shadow-sm" : "text-slate-500 hover:text-slate-700"}`}
                >
                  <FileText size={14} /> Single
                </button>
                <button
                  onClick={() => {
                    setMode("batch");
                    setText(BATCH_SAMPLE);
                    setError(null);
                  }}
                  className={`flex items-center gap-2 px-3 py-1.5 text-xs font-semibold rounded-md transition-all ${mode === "batch" ? "bg-white text-indigo-600 shadow-sm" : "text-slate-500 hover:text-slate-700"}`}
                >
                  <Layers size={14} /> Batch
                </button>
              </div>
            </div>

            <h1 className="text-3xl font-extrabold text-slate-900 tracking-tight leading-tight">
              {mode === "single"
                ? "Analyze Customer Feedback"
                : "Bulk Sentiment Analysis"}
            </h1>
            <p className="text-slate-500 mt-2 text-sm leading-relaxed">
              {mode === "single"
                ? "Paste a single review to detect aspects and predict ratings instantly."
                : "Paste multiple reviews (one per line) or upload a CSV file."}
            </p>
          </div>

          {/* Input Area */}
          <div className="flex-1 flex flex-col gap-4">
            <div className="relative group flex-1">
              <div className="absolute -inset-0.5 bg-gradient-to-r from-indigo-500 to-purple-600 rounded-2xl opacity-20 group-hover:opacity-40 transition duration-500 blur"></div>
              <Textarea
                placeholder={
                  mode === "single"
                    ? "Paste review here..."
                    : "Review 1...\nReview 2...\nReview 3..."
                }
                className="relative h-full min-h-[250px] p-6 text-base bg-white border-0 shadow-sm rounded-xl resize-none focus:ring-2 focus:ring-indigo-500/50 text-slate-700 placeholder:text-slate-400 font-mono md:font-sans"
                value={text}
                onChange={(e) => setText(e.target.value)}
              />

              {/* CSV Upload Overlay Button (Only in Batch Mode) */}
              {mode === "batch" && (
                <div className="absolute bottom-4 right-4">
                  <input
                    type="file"
                    accept=".csv,.txt"
                    ref={fileInputRef}
                    className="hidden"
                    onChange={handleFileUpload}
                  />
                  <Button
                    variant="outline"
                    size="sm"
                    className="bg-white/90 backdrop-blur hover:bg-indigo-50 text-indigo-600 border-indigo-200 shadow-sm gap-2"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <FileSpreadsheet size={16} /> Upload CSV
                  </Button>
                </div>
              )}
            </div>

            {/* Quick Actions (Only for Single Mode) */}
            {mode === "single" && (
              <div className="flex flex-wrap gap-2">
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider py-1.5">
                  Examples:
                </span>
                {SAMPLE_REVIEWS.map((sample, i) => (
                  <button
                    key={i}
                    onClick={() => {
                      setText(sample.text);
                    }}
                    className="text-xs bg-white border border-slate-200 hover:border-indigo-300 hover:text-indigo-600 px-3 py-1.5 rounded-full transition-all shadow-sm hover:shadow-md"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            )}

            {error && (
              <Alert
                variant="destructive"
                className="mt-2 bg-red-50 border-red-100 text-red-600"
              >
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            <Button
              className="h-14 mt-2 text-lg font-semibold bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 text-white rounded-xl shadow-xl shadow-indigo-200 transition-all hover:scale-[1.02] active:scale-[0.98]"
              onClick={handleAnalyze}
              disabled={loading || !text}
            >
              {loading ? (
                <>
                  {" "}
                  <Loader2 className="mr-2 h-5 w-5 animate-spin" />{" "}
                  Processing...{" "}
                </>
              ) : (
                <>
                  {" "}
                  <Zap className="mr-2 h-5 w-5 fill-current" />{" "}
                  {mode === "single"
                    ? "Analyze Review"
                    : "Run Batch Process"}{" "}
                </>
              )}
            </Button>
          </div>
        </div>

        {/* === RIGHT PANEL: RESULTS === */}
        <div className="w-full md:w-[50%] bg-slate-50/50 p-8 md:p-10 flex flex-col relative overflow-hidden">
          <div className="absolute inset-0 bg-grid-slate-200/50 [mask-image:linear-gradient(0deg,white,transparent)] pointer-events-none" />

          {/* --- SINGLE RESULT VIEW --- */}
          {mode === "single" &&
            (singleResult ? (
              <div className="relative z-10 flex flex-col h-full justify-center space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
                {/* Score Card */}
                <div className="bg-white p-8 rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 text-center relative overflow-hidden">
                  <div
                    className={`absolute top-0 left-0 w-full h-1 ${singleResult.rating >= 4 ? "bg-emerald-500" : singleResult.rating >= 2.5 ? "bg-amber-500" : "bg-rose-500"}`}
                  />

                  <div className="text-sm text-slate-400 font-medium mb-1">
                    Predicted Rating
                  </div>
                  <div className="text-6xl font-black tracking-tight mb-2 text-slate-800">
                    {singleResult.rating.toFixed(1)}
                  </div>
                  <div className="flex justify-center scale-110 mb-4">
                    <StarRating rating={singleResult.rating} />
                  </div>
                </div>

                {/* Aspects */}
                <div className="space-y-3">
                  <h3 className="text-sm font-bold text-slate-400 uppercase tracking-widest pl-1">
                    Identified Aspects
                  </h3>
                  <div className="grid grid-cols-1 gap-2">
                    {singleResult.aspects.length > 0 ? (
                      singleResult.aspects.map((asp, idx) => (
                        <AspectCard key={idx} aspect={asp} />
                      ))
                    ) : (
                      <div className="text-center p-4 border border-dashed border-slate-300 rounded-xl text-slate-400 text-sm">
                        No specific features detected.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <EmptyState title="Ready for Analysis" />
            ))}

          {/* --- BATCH RESULT VIEW --- */}
          {mode === "batch" &&
            (batchResults.length > 0 ? (
              <div className="relative z-10 flex flex-col h-full animate-in fade-in slide-in-from-bottom-4 duration-700">
                {/* Batch Summary Header */}
                <div className="flex items-center justify-between mb-6 bg-white p-4 rounded-2xl border border-slate-100 shadow-sm">
                  <div>
                    <div className="text-xs text-slate-400 uppercase font-bold tracking-wider">
                      Average Rating
                    </div>
                    <div className="text-2xl font-black text-slate-800 flex items-center gap-2">
                      {batchStats.avgRating.toFixed(1)}
                      <StarRating rating={batchStats.avgRating} />
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs text-slate-400 uppercase font-bold tracking-wider">
                      Processed
                    </div>
                    <div className="text-sm font-medium text-indigo-600">
                      {batchResults.length} reviews in{" "}
                      {batchStats.totalTime.toFixed(2)}s
                    </div>
                  </div>
                </div>

                {/* Scrollable List */}
                <div className="flex-1 overflow-y-auto pr-2 space-y-3 custom-scrollbar max-h-[500px]">
                  {batchResults.map((res, idx) => (
                    <div
                      key={idx}
                      className="bg-white p-4 rounded-xl border border-slate-100 shadow-sm hover:shadow-md transition-all"
                    >
                      <div className="flex justify-between items-start mb-2">
                        <div
                          className={`px-2 py-0.5 rounded text-xs font-bold ${res.rating >= 4 ? "bg-emerald-100 text-emerald-700" : res.rating >= 2.5 ? "bg-amber-100 text-amber-700" : "bg-rose-100 text-rose-700"}`}
                        >
                          {res.rating.toFixed(1)} ★
                        </div>
                        <div className="text-[10px] text-slate-400">
                          {res.latency_seconds.toFixed(2)}s
                        </div>
                      </div>

                      <p className="text-sm text-slate-600 line-clamp-2 mb-3 italic">
                        {res.original_text}
                      </p>

                      <div className="flex flex-wrap gap-1.5">
                        {res.aspects.slice(0, 3).map((asp, i) => (
                          <span
                            key={i}
                            className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium border ${
                              asp.sentiment === "positive"
                                ? "bg-emerald-50 border-emerald-100 text-emerald-600"
                                : asp.sentiment === "negative"
                                  ? "bg-rose-50 border-rose-100 text-rose-600"
                                  : "bg-amber-50 border-amber-100 text-amber-600"
                            }`}
                          >
                            {asp.aspect}
                          </span>
                        ))}
                        {res.aspects.length > 3 && (
                          <span className="text-[10px] text-slate-400">
                            +{res.aspects.length - 3} more
                          </span>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <EmptyState
                title="Batch Processor Ready"
                desc="Enter reviews line-by-line to start or upload a CSV."
              />
            ))}
        </div>
      </div>

      <div className="absolute bottom-4 text-slate-400 text-xs font-medium">
        Designed for <span className="text-indigo-500">TED University</span> •
        ReviewMind AI © 2026
      </div>
    </main>
  );
}

// --- SUB COMPONENTS ---

function AspectCard({ aspect }: { aspect: Aspect }) {
  return (
    <div className="bg-white p-3 rounded-xl border border-slate-100 shadow-sm flex items-center justify-between">
      <span className="font-medium text-slate-700 capitalize flex items-center gap-2">
        <span
          className={`w-2 h-2 rounded-full ${
            aspect.sentiment === "positive"
              ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.6)]"
              : aspect.sentiment === "negative"
                ? "bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.6)]"
                : "bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.6)]"
          }`}
        />
        {aspect.aspect}
      </span>
      <span
        className={`text-xs font-bold uppercase ${
          aspect.sentiment === "positive"
            ? "text-emerald-600"
            : aspect.sentiment === "negative"
              ? "text-rose-600"
              : "text-amber-600"
        }`}
      >
        {aspect.sentiment}
      </span>
    </div>
  );
}

function EmptyState({ title, desc }: { title: string; desc?: string }) {
  return (
    <div className="h-full flex flex-col items-center justify-center text-center p-6 opacity-50 select-none">
      <div className="w-24 h-24 bg-indigo-50 rounded-full flex items-center justify-center mb-6 animate-pulse">
        <BarChart3 className="w-10 h-10 text-indigo-300" />
      </div>
      <h3 className="text-xl font-bold text-slate-800">{title}</h3>
      <p className="text-slate-500 mt-2 text-sm max-w-[200px]">
        {desc || "Analysis results will appear here."}
      </p>
    </div>
  );
}
