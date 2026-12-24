"use client";

import Link from "next/link";
import { useFleetRecommendations } from "@/lib/hooks";
import { AlertOctagon, ArrowRight } from "lucide-react";

/** The five highest-scoring chargers in the fleet, independent of the table's filters. */
export function TopRisk() {
  const { data } = useFleetRecommendations({ page: 1, limit: 5, sort: "risk_desc" });

  return (
    <div className="rounded-2xl border border-critical/20 bg-card overflow-hidden">
      <div className="px-5 py-3.5 border-b border-border/40 bg-critical/[0.03]">
        <h3 className="text-xs font-bold uppercase tracking-widest text-critical">
          Highest Risk
        </h3>
      </div>
      <div className="divide-y divide-border/30">
        {data?.items.map((item) => (
          <Link
            key={item.charger_id}
            href={`/charger/${item.charger_id}`}
            className="group flex items-center gap-3 px-5 py-3.5 hover:bg-critical/[0.03] transition-colors"
          >
            <div className="flex items-center justify-center w-8 h-8 rounded-xl bg-critical/10 shrink-0">
              <AlertOctagon className="w-4 h-4 text-critical" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 mb-0.5">
                <span className="font-mono text-xs font-bold text-foreground">
                  {item.charger_id}
                </span>
                <span className="font-mono text-[10px] font-bold text-critical">
                  {item.risk_percent.toFixed(1)}%
                </span>
              </div>
              <span className="block text-[10px] text-muted-foreground truncate">
                {item.top_cause}
              </span>
            </div>
            <ArrowRight className="w-3.5 h-3.5 text-muted-foreground/30 group-hover:text-critical/60 transition-colors shrink-0" />
          </Link>
        ))}
      </div>
    </div>
  );
}
