"use client";

import { FormEvent, useState, useTransition } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

const SAMPLE_QUERIES = [
  "What is a Non-Disclosure Agreement?",
  "What is the stamp duty requirement in India?",
  "Explain leave and license agreement obligations."
];

const EMPTY_CHART = [
  { name: "Constitutional Law", confidence: 0, highlight: false },
  { name: "Civil Law", confidence: 0, highlight: false },
  { name: "Criminal Law", confidence: 0, highlight: false },
  { name: "Contract Law", confidence: 0, highlight: false },
  { name: "Statutory Penalties", confidence: 0, highlight: false }
];

type Citation = {
  chunk_id: string;
  source_name: string;
  source_path: string;
  page_number: number;
  case_category: string;
  excerpt: string;
  full_text: string;
  fusion_score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
  dense_score: number | null;
  sparse_score: number | null;
};

type PredictionBarDatum = {
  name: string;
  confidence: number;
  highlight: boolean;
};

type AskResponse = {
  query: string;
  answer: string;
  predicted_case_type: string;
  predicted_confidence: number;
  chart_data: PredictionBarDatum[];
  citations: Citation[];
  generated_with: string;
};

function formatPercent(value: number) {
  return `${value.toFixed(1)}%`;
}

export default function Page() {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [isPending, startTransition] = useTransition();

  const chartData = result?.chart_data.length ? result.chart_data : EMPTY_CHART;
  const sidebarPredictions = result ? chartData.slice(0, 3) : [];

  function submitQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const trimmedQuery = query.trim();
    if (!trimmedQuery) {
      setError("Please enter a legal query before running the analysis.");
      return;
    }

    setError(null);

    startTransition(async () => {
      try {
        setResult(null);
        setActiveCitation(null);

        const response = await fetch(`${API_URL}/ask`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({
            query: trimmedQuery,
            top_k: 5
          })
        });

        const payload = (await response.json().catch(() => null)) as
          | AskResponse
          | { detail?: string }
          | null;

        if (!response.ok) {
          const message =
            payload && "detail" in payload && payload.detail
              ? payload.detail
              : "The backend could not complete this legal intelligence request.";
          throw new Error(message);
        }

        if (!payload || !("answer" in payload)) {
          throw new Error("The backend returned an unexpected response payload.");
        }

        setResult(payload);
      } catch (submissionError) {
        const message =
          submissionError instanceof Error
            ? submissionError.message
            : "Unable to reach the Legal Intelligence backend.";
        setError(message);
      }
    });
  }

  return (
    <div className="min-h-screen bg-[#FDFCFB] text-slate-900">
      <div className="grid min-h-screen lg:grid-cols-[300px_1fr]">
        <aside className="border-r border-white/10 bg-[#1E293B] px-6 py-8 text-slate-100">
          <div className="flex h-full flex-col gap-8">
            <div className="space-y-8">
              <div className="space-y-4">
                <div className="inline-flex items-center rounded-full border border-white/10 bg-white/5 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.28em] text-slate-300">
                  Legal Intelligence
                </div>
                <div className="space-y-3">
                  <h1 className="legal-answer text-4xl font-semibold leading-tight text-white">
                    Multi-RAG Legal Research Desk
                  </h1>
                  <p className="text-sm leading-7 text-slate-300">
                    Authority-grade retrieval across constitutional, civil, contractual,
                    and statutory material with dense and sparse ranking fusion.
                  </p>
                </div>
              </div>

              <div className="grid gap-4">
                <div className="rounded-3xl border border-white/10 bg-white/5 p-5">
                  <p className="text-xs uppercase tracking-[0.2em] text-slate-400">
                    Retrieval Stack
                  </p>
                  <p className="mt-3 text-sm leading-7 text-slate-200">
                    FAISS semantic search, BM25 keyword recall, and Reciprocal Rank Fusion
                    aligned to the notebook chunking pipeline.
                  </p>
                </div>
                <div className="rounded-3xl border border-white/10 bg-white/5 p-5">
                  <p className="text-xs uppercase tracking-[0.2em] text-slate-400">
                    Source Corpus
                  </p>
                  <ul className="mt-3 space-y-2 text-sm text-slate-200">
                    <li>Constitution of India</li>
                    <li>Indian Legal Documentation Dataset</li>
                    <li>Legal Sections Reference</li>
                  </ul>
                </div>
                <div className="rounded-3xl border border-white/10 bg-gradient-to-br from-white/10 to-white/5 p-5">
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="text-xs uppercase tracking-[0.2em] text-slate-400">
                        Prediction Output
                      </p>
                      <p className="mt-3 text-sm leading-7 text-slate-200">
                        This panel updates from the backend after each `/ask` response.
                      </p>
                    </div>
                    <a
                      href="#prediction-chart"
                      className="rounded-full border border-white/10 bg-white/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-200 transition hover:bg-white/15"
                    >
                      Open Chart
                    </a>
                  </div>

                  <div className="mt-5 rounded-[24px] border border-white/10 bg-slate-950/10 p-4">
                    <p className="text-sm leading-7 text-slate-200">
                      {result
                        ? `Latest result: ${result.predicted_case_type} at ${formatPercent(
                            result.predicted_confidence
                          )} confidence.`
                        : "Run a query to populate the live prediction summary from the backend."}
                    </p>
                    <div className="mt-4 space-y-3">
                      {sidebarPredictions.length ? (
                        sidebarPredictions.map((item) => (
                          <div key={item.name} className="space-y-2">
                            <div className="flex items-center justify-between gap-3 text-xs font-medium text-slate-200">
                              <span>{item.name}</span>
                              <span>{formatPercent(item.confidence)}</span>
                            </div>
                            <div className="h-2 overflow-hidden rounded-full bg-white/10">
                              <div
                                className={`h-full rounded-full ${
                                  item.highlight ? "bg-white" : "bg-slate-400"
                                }`}
                                style={{ width: `${Math.max(item.confidence, 4)}%` }}
                              />
                            </div>
                          </div>
                        ))
                      ) : (
                        <div className="rounded-2xl border border-dashed border-white/10 px-4 py-4 text-sm leading-6 text-slate-300">
                          No prediction data yet.
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                <div className="rounded-3xl border border-white/10 bg-gradient-to-br from-white/10 to-white/5 p-5">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <p className="text-xs uppercase tracking-[0.2em] text-slate-400">
                        Leading Category
                      </p>
                      <p className="mt-3 legal-answer text-3xl font-semibold leading-tight text-white">
                        {result?.predicted_case_type ?? "Pending analysis"}
                      </p>
                      <p className="mt-3 text-sm leading-7 text-slate-200">
                        {result
                          ? "Updated from the hybrid retrieval confidence profile."
                          : "This card fills in as soon as the backend returns a ranked case prediction."}
                      </p>
                    </div>
                    <div className="rounded-2xl bg-white px-3 py-2 text-sm font-semibold text-slate-900">
                      {result ? formatPercent(result.predicted_confidence) : "0.0%"}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </aside>

        <main className="px-6 py-8 sm:px-10 lg:px-14 lg:py-10 xl:px-16 2xl:px-24">
          <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-8 2xl:gap-10">
            <section className="rounded-[36px] border border-[rgba(15,23,42,0.08)] bg-[rgba(255,255,255,0.78)] p-7 shadow-[0_24px_80px_rgba(15,23,42,0.08)] backdrop-blur sm:p-8 xl:p-10">
              <div className="flex flex-col gap-7 xl:gap-8">
                <div className="flex flex-col gap-4 xl:gap-8">
                  <div className="max-w-4xl space-y-3">
                    <p className="text-xs font-semibold uppercase tracking-[0.28em] text-slate-500">
                      Case Analysis Workspace
                    </p>
                    <h2 className="legal-answer text-4xl font-semibold leading-tight text-[#0F172A] xl:text-[3.35rem]">
                      Search legal context, inspect citations, and review case prediction
                      confidence.
                    </h2>
                  </div>
                </div>

                <form className="space-y-5" onSubmit={submitQuestion}>
                  <label className="block">
                    <span className="mb-3 block text-sm font-medium text-slate-700">
                      Legal query
                    </span>
                    <div className="flex flex-col gap-4 xl:flex-row xl:items-end">
                      <textarea
                        value={query}
                        onChange={(event) => setQuery(event.target.value)}
                        rows={3}
                        placeholder="Ask a question about constitutional provisions, agreements, duties, or statutory penalties."
                        className="min-h-[118px] flex-1 rounded-[26px] border border-[rgba(15,23,42,0.1)] bg-white px-5 py-3.5 text-base leading-7 text-slate-900 shadow-sm outline-none transition focus:border-[#0F172A] focus:ring-2 focus:ring-[rgba(15,23,42,0.08)] xl:min-h-[112px]"
                      />
                      <button
                        type="submit"
                        disabled={isPending}
                        className="inline-flex min-w-[220px] items-center justify-center self-start rounded-[26px] bg-[#0F172A] px-6 py-4 text-base font-semibold text-white shadow-[0_12px_30px_rgba(15,23,42,0.14)] transition hover:bg-[#162235] disabled:cursor-not-allowed disabled:opacity-70 xl:self-auto"
                      >
                        {isPending ? "Analyzing Legal Context..." : "Run Legal Analysis"}
                      </button>
                    </div>
                  </label>

                  <div className="flex flex-wrap gap-3">
                    {SAMPLE_QUERIES.map((sample) => (
                      <button
                        key={sample}
                        type="button"
                        onClick={() => setQuery(sample)}
                        className="rounded-full border border-[rgba(15,23,42,0.12)] bg-white px-4 py-2 text-sm text-slate-700 transition hover:border-[#0F172A] hover:text-[#0F172A]"
                      >
                        {sample}
                      </button>
                    ))}
                  </div>
                </form>
              </div>
            </section>

            {error ? (
              <section className="rounded-[28px] border border-[rgba(185,28,28,0.14)] bg-[rgba(254,242,242,0.9)] px-5 py-4 text-sm text-red-700">
                {error}
              </section>
            ) : null}

            <section className="grid gap-8 xl:grid-cols-[minmax(0,1.45fr)_minmax(380px,0.78fr)] 2xl:gap-10">
              <article className="space-y-8">
                <div
                  id="prediction-chart"
                  className="rounded-[32px] border border-[rgba(15,23,42,0.08)] bg-white/85 p-7 shadow-[0_24px_80px_rgba(15,23,42,0.06)] backdrop-blur xl:p-8"
                >
                  <div className="flex flex-col gap-4 border-b border-[rgba(15,23,42,0.08)] pb-6 sm:flex-row sm:items-start sm:justify-between">
                    <div>
                      <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                        Generated Legal Response
                      </p>
                      <h3 className="mt-2 legal-answer text-3xl font-semibold text-[#0F172A]">
                        Counsel-Style Synthesis
                      </h3>
                    </div>
                    <div className="rounded-2xl border border-[rgba(15,23,42,0.08)] bg-[#F8FAFC] px-4 py-3 text-sm text-slate-600">
                      {result ? `Model: ${result.generated_with}` : "Awaiting backend response"}
                    </div>
                  </div>

                  {result ? (
                    <div className="space-y-6 pt-6">
                      <div className="rounded-[28px] border border-[rgba(15,23,42,0.08)] bg-[linear-gradient(180deg,rgba(255,255,255,0.96),rgba(248,250,252,0.96))] px-6 py-7 xl:px-7 xl:py-8">
                        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
                          Query
                        </p>
                        <p className="max-w-[68ch] text-base leading-8 text-slate-700">
                          {result.query}
                        </p>
                        <div className="mt-5 h-px bg-[rgba(15,23,42,0.08)]" />
                        <div className="mt-6 max-w-[68ch] whitespace-pre-wrap text-[21px] font-medium leading-10 tracking-[0.01em] text-[#132238]">
                          {result.answer}
                        </div>
                      </div>

                      <div className="rounded-[28px] border border-[rgba(15,23,42,0.08)] bg-[#FCFCFB] p-6 xl:p-7">
                        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                          <div>
                            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
                              Source Citations
                            </p>
                            <h4 className="mt-1 text-xl font-semibold text-[#0F172A]">
                              Expand retrieved evidence
                            </h4>
                          </div>
                          <div className="rounded-full bg-[#E2E8F0] px-3 py-1 text-sm font-medium text-slate-700">
                            {result.citations.length} supporting chunks
                          </div>
                        </div>

                        <div className="mt-6 space-y-4">
                          {result.citations.map((citation) => (
                            <button
                              key={citation.chunk_id}
                              type="button"
                              onClick={() =>
                                setActiveCitation((current) =>
                                  current?.chunk_id === citation.chunk_id ? null : citation
                                )
                              }
                              className="group block w-full rounded-[24px] border border-[rgba(15,23,42,0.09)] bg-white p-5 text-left transition hover:border-[rgba(15,23,42,0.18)] hover:shadow-[0_18px_40px_rgba(15,23,42,0.06)]"
                            >
                              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                                <div>
                                  <p className="text-sm font-semibold text-[#0F172A]">
                                    {citation.source_name}
                                  </p>
                                  <p className="mt-1 text-sm text-slate-600">
                                    Page {citation.page_number} • {citation.case_category}
                                  </p>
                                </div>
                                <div className="flex flex-wrap gap-2 text-xs text-slate-600">
                                  <span className="rounded-full bg-slate-100 px-3 py-1">
                                    Fusion {citation.fusion_score.toFixed(3)}
                                  </span>
                                  <span className="rounded-full bg-slate-100 px-3 py-1">
                                    Dense Rank {citation.dense_rank ?? "-"}
                                  </span>
                                  <span className="rounded-full bg-slate-100 px-3 py-1">
                                    BM25 Rank {citation.sparse_rank ?? "-"}
                                  </span>
                                </div>
                              </div>
                              <div className="mt-4 border-t border-[rgba(15,23,42,0.08)] pt-5 text-sm leading-7 text-slate-700">
                                {citation.excerpt}
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="pt-5">
                      <div className="rounded-[28px] border border-dashed border-[rgba(15,23,42,0.12)] bg-[rgba(248,250,252,0.8)] px-5 py-12 text-center">
                        <p className="text-sm uppercase tracking-[0.24em] text-slate-500">
                          Waiting for analysis
                        </p>
                        <p className="legal-answer mt-3 text-2xl text-[#0F172A]">
                          Submit a query to generate the legal response.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </article>

              <aside className="space-y-6">
                <div className="rounded-[32px] border border-[rgba(15,23,42,0.08)] bg-white/85 p-7 shadow-[0_24px_80px_rgba(15,23,42,0.06)] backdrop-blur xl:p-8">
                  <div className="space-y-3">
                    <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                      Case Prediction Confidence
                    </p>
                    <h3 className="legal-answer text-3xl font-semibold text-[#0F172A]">
                      Classification Outlook
                    </h3>
                    <p className="text-sm leading-7 text-slate-600">
                      Confidence is derived from the fused legal evidence and chunk metadata
                      returned by the backend.
                    </p>
                  </div>

                  <div className="mt-6 rounded-[28px] border border-[rgba(15,23,42,0.08)] bg-[#FCFCFB] p-5">
                    <div className="h-[340px] w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={chartData}
                          layout="vertical"
                          margin={{ top: 12, right: 92, left: 0, bottom: 12 }}
                        >
                          <CartesianGrid stroke="rgba(15, 23, 42, 0.08)" horizontal={false} />
                          <XAxis type="number" domain={[0, 100]} tickFormatter={formatPercent} />
                          <YAxis
                            type="category"
                            dataKey="name"
                            width={122}
                            tick={{ fill: "#334155", fontSize: 12 }}
                          />
                          <Tooltip
                            cursor={{ fill: "rgba(148, 163, 184, 0.15)" }}
                            formatter={(value: number) => formatPercent(value)}
                            contentStyle={{
                              borderRadius: 18,
                              border: "1px solid rgba(15,23,42,0.08)",
                              backgroundColor: "#FFFFFF",
                              boxShadow: "0 18px 35px rgba(15,23,42,0.08)"
                            }}
                          />
                          <Bar dataKey="confidence" radius={[0, 10, 10, 0]}>
                            <LabelList
                              dataKey="confidence"
                              position="right"
                              formatter={(value: number) => formatPercent(value)}
                            />
                            {chartData.map((entry) => (
                              <Cell
                                key={entry.name}
                                fill={entry.highlight ? "#0F172A" : "#CBD5E1"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="mt-6 rounded-[28px] border border-[rgba(15,23,42,0.08)] bg-[#F8FAFC] p-6">
                    <p className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
                      Leading Category
                    </p>
                    <div className="mt-3 flex items-start justify-between gap-4">
                      <div>
                        <p className="legal-answer text-2xl font-semibold text-[#0F172A]">
                          {result?.predicted_case_type ?? "Pending analysis"}
                        </p>
                        <p className="mt-2 text-sm text-slate-600">
                          {result
                            ? `${formatPercent(result.predicted_confidence)} confidence from fused retrieval evidence.`
                            : "Run a query to populate the confidence distribution."}
                        </p>
                      </div>
                      <div className="rounded-2xl bg-[#0F172A] px-4 py-3 text-sm font-semibold text-white">
                        {result ? formatPercent(result.predicted_confidence) : "0.0%"}
                      </div>
                    </div>
                  </div>
                </div>
              </aside>
            </section>
          </div>
        </main>
      </div>

      {activeCitation ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[rgba(15,23,42,0.32)] p-4 backdrop-blur-sm sm:p-8"
          onClick={() => setActiveCitation(null)}
        >
          <div
            className="relative max-h-[88vh] w-full max-w-4xl overflow-hidden rounded-[32px] border border-[rgba(255,255,255,0.65)] bg-[rgba(255,255,255,0.95)] shadow-[0_32px_90px_rgba(15,23,42,0.22)]"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => setActiveCitation(null)}
              className="absolute right-5 top-5 inline-flex h-11 w-11 items-center justify-center rounded-full border border-[rgba(15,23,42,0.08)] bg-white text-2xl text-slate-700 transition hover:bg-slate-100"
              aria-label="Close citation inspector"
            >
              ×
            </button>

            <div className="max-h-[88vh] overflow-y-auto px-6 py-6 sm:px-8 sm:py-8">
              <div className="pr-14">
                <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                  Retrieved Evidence
                </p>
                <h3 className="mt-3 text-2xl font-semibold text-[#0F172A] sm:text-3xl">
                  {activeCitation.source_name}
                </h3>
                <p className="mt-2 text-sm text-slate-600">
                  Page {activeCitation.page_number} • {activeCitation.case_category}
                </p>
              </div>

              <div className="mt-5 flex flex-wrap gap-2 text-xs text-slate-600">
                <span className="rounded-full bg-slate-100 px-3 py-1">
                  Fusion {activeCitation.fusion_score.toFixed(3)}
                </span>
                <span className="rounded-full bg-slate-100 px-3 py-1">
                  Dense Rank {activeCitation.dense_rank ?? "-"}
                </span>
                <span className="rounded-full bg-slate-100 px-3 py-1">
                  BM25 Rank {activeCitation.sparse_rank ?? "-"}
                </span>
              </div>

              <div className="mt-6 rounded-[28px] border border-[rgba(15,23,42,0.08)] bg-white px-5 py-6 sm:px-6">
                <div className="whitespace-pre-wrap text-[17px] leading-8 text-slate-700">
                  {activeCitation.full_text}
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
