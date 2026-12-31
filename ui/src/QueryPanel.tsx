import { useState } from "react";
import { MessageSquareText, Send, Sparkles } from "lucide-react";
import { api, type Crossing } from "./types";
import type { Review } from "./analysis";
import { answerLocally, type Evidence, type QueryAnswer } from "./query";

const SUGGESTIONS = [
  "Summary",
  "How many crossed right to left?",
  "First crossing",
  "Busiest window",
];

export function QueryPanel({
  result,
  choose,
  seek,
}: {
  result?: Review;
  choose: (e: Crossing) => void;
  seek: (timeS: number) => void;
}) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [reply, setReply] = useState<QueryAnswer>();

  if (!result) return null;

  async function submit(text: string) {
    const clean = text.trim();
    if (!clean || !result) return;
    setQuestion(clean);
    if (result.api) {
      setBusy(true);
      try {
        const remote: QueryAnswer = await api(result.api + "/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: clean, use_vlm: true }),
        });
        setReply(remote);
        return;
      } catch {
        // Fall back to deterministic local log query if server endpoint is unavailable.
      } finally {
        setBusy(false);
      }
    }
    setReply(answerLocally(clean, result.events, result.metrics));
  }

  function inspectEvidence(item: Evidence) {
    if (!result) return;
    const match = result.events.find(
      (e) =>
        e.frame === item.frame &&
        (item.track_id === null || e.track_id === item.track_id),
    );
    if (match) choose(match);
    else seek(item.time_s);
  }

  return (
    <section className="query-panel" aria-label="Ask video">
      <div className="panel-title">
        <MessageSquareText />
        <h2>Ask video</h2>
        <span className="grow" />
        <small className="query-badge">
          {reply?.mode === "vlm" ? (
            <>
              <Sparkles /> {reply.model || "VLM"}
            </>
          ) : (
            "Timestamped evidence"
          )}
        </small>
      </div>
      <form
        className="query-form"
        onSubmit={(e) => {
          e.preventDefault();
          submit(question);
        }}
      >
        <input
          type="text"
          value={question}
          placeholder="Ask about crossings, tracks, or times…"
          aria-label="Ask a question about this video"
          onChange={(e) => setQuestion(e.target.value)}
          disabled={busy}
        />
        <button
          type="submit"
          aria-label="Submit video query"
          disabled={busy || !question.trim()}
        >
          <Send />
        </button>
      </form>
      <div className="query-chips" role="group" aria-label="Suggested queries">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            disabled={busy}
            onClick={() => submit(s)}
          >
            {s}
          </button>
        ))}
      </div>
      {reply && (
        <div className="query-reply" aria-live="polite">
          <p>{reply.answer}</p>
          {reply.evidence.length > 0 && (
            <div className="query-evidence">
              {reply.evidence.map((ev, i) => (
                <button
                  key={`${ev.frame}-${ev.track_id ?? "k"}-${i}`}
                  type="button"
                  onClick={() => inspectEvidence(ev)}
                  title={ev.reason}
                >
                  <b>{ev.timestamp}</b>
                  <span>
                    F{ev.frame} · {ev.label}
                    {ev.track_id !== null ? ` #${ev.track_id}` : ""}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
