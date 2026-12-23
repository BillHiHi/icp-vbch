import type { ActionItem, MeetingSummary } from "@/types/meeting";

interface SummaryColumnProps {
  summary: MeetingSummary;
}

export default function SummaryColumn({ summary }: SummaryColumnProps) {
  return (
    <div className="flex flex-col h-full bg-white dark:bg-zinc-900 rounded-2xl border border-zinc-200 dark:border-zinc-800 shadow-sm overflow-hidden">
      {/* Header */}
      <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/70 sticky top-0 z-10 backdrop-blur">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-zinc-700 dark:text-zinc-300">
          Biên bản tóm tắt cuộc họp
        </h3>
      </div>

      <div className="flex-1 overflow-y-auto p-5 space-y-6">
        {/* Main Points */}
        <section>
          <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100 flex items-center gap-2 mb-2">
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-indigo-100 text-indigo-700 dark:bg-indigo-900/50 dark:text-indigo-300 text-xs">
              1
            </span>
            Nội dung chính (Main Points)
          </h4>
          <ul className="space-y-2 text-sm text-zinc-700 dark:text-zinc-300 list-disc list-inside">
            {summary.main_points.map((point, idx) => (
              <li key={`point-${idx}`} className="leading-relaxed">
                {point}
              </li>
            ))}
          </ul>
        </section>

        {/* Decisions */}
        <section>
          <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100 flex items-center gap-2 mb-2">
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-emerald-100 text-emerald-700 dark:bg-emerald-900/50 dark:text-emerald-300 text-xs">
              2
            </span>
            Kết luận & Quyết định (Decisions)
          </h4>
          <ul className="space-y-2 text-sm text-zinc-700 dark:text-zinc-300 list-disc list-inside">
            {summary.decisions.map((decision, idx) => (
              <li key={`decision-${idx}`} className="leading-relaxed">
                {decision}
              </li>
            ))}
          </ul>
        </section>

        {/* Action Items */}
        <section>
          <h4 className="text-sm font-bold text-zinc-900 dark:text-zinc-100 flex items-center gap-2 mb-3">
            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-amber-100 text-amber-700 dark:bg-amber-900/50 dark:text-amber-300 text-xs">
              3
            </span>
            Phân công công việc (Action Items)
          </h4>
          <div className="overflow-x-auto border border-zinc-200 dark:border-zinc-800 rounded-xl">
            <table className="min-w-full divide-y divide-zinc-200 dark:divide-zinc-800 text-left text-xs">
              <thead className="bg-zinc-50 dark:bg-zinc-800/60 font-semibold text-zinc-700 dark:text-zinc-300">
                <tr>
                  <th className="py-2.5 px-3">Nhiệm vụ (Task)</th>
                  <th className="py-2.5 px-3">Phụ trách (Owner)</th>
                  <th className="py-2.5 px-3">Hạn chót (Deadline)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-200 dark:divide-zinc-800 text-zinc-800 dark:text-zinc-200">
                {summary.action_items.map((item: ActionItem, idx: number) => (
                  <tr
                    key={`item-${idx}`}
                    className="hover:bg-zinc-50/50 dark:hover:bg-zinc-800/40"
                  >
                    <td className="py-2.5 px-3 font-medium">{item.task}</td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span className="inline-block px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300">
                        {item.owner}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap text-zinc-500 dark:text-zinc-400">
                      {item.deadline}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
