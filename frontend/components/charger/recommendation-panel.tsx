"use client";

import { cn } from "@/lib/utils";
import type { ChargerDetail } from "@/lib/types";
import {
  BotMessageSquare,
  CheckCircle2,
  AlertCircle,
  Info,
} from "lucide-react";

interface RecommendationPanelProps {
  charger: ChargerDetail;
}

const URGENCY_CONFIG = {
  immediate: {
    label: "Immediate Action Required",
    icon: AlertCircle,
    colorClass: "text-critical",
    bgClass: "bg-critical/8",
    borderClass: "border-critical/20",
    ringClass: "ring-critical/20",
  },
  soon: {
    label: "Action Needed Soon",
    icon: Info,
    colorClass: "text-warning",
    bgClass: "bg-warning/8",
    borderClass: "border-warning/20",
    ringClass: "ring-warning/20",
  },
  monitor: {
    label: "Continue Monitoring",
    icon: CheckCircle2,
    colorClass: "text-safe",
    bgClass: "bg-safe/8",
    borderClass: "border-safe/20",
    ringClass: "ring-safe/20",
  },
};

export function RecommendationPanel({ charger }: RecommendationPanelProps) {
  const { recommendation } = charger;
  const urgency = URGENCY_CONFIG[recommendation.urgency];
  const UrgencyIcon = urgency.icon;

  return (
    <div className="rounded-2xl border border-border/60 bg-card overflow-hidden animate-fade-in">
      {/* Header */}
      <div className="flex items-center gap-3 px-6 py-4 border-b border-border/40">
        <div className="flex items-center justify-center w-9 h-9 rounded-xl bg-primary/10">
          <BotMessageSquare className="w-[18px] h-[18px] text-primary" />
        </div>
        <div>
          <h2 className="text-sm font-bold text-foreground">
            Copilot Recommendation
          </h2>
          <p className="text-[10px] text-muted-foreground">
            Rule-based actions for the largest risk factors
          </p>
        </div>
      </div>

      <div className="p-6">
        {/* Urgency banner */}
        <div
          className={cn(
            "flex items-center gap-2.5 px-4 py-3 rounded-xl border mb-6",
            urgency.bgClass,
            urgency.borderClass
          )}
        >
          <UrgencyIcon
            className={cn("w-4 h-4 shrink-0", urgency.colorClass)}
          />
          <span className={cn("text-sm font-bold", urgency.colorClass)}>
            {urgency.label}
          </span>
        </div>

        {/* Two column: Diagnosis + Actions */}
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          {/* Diagnosis */}
          <div className="lg:col-span-2">
            <h3 className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted-foreground mb-3">
              Diagnosis
            </h3>
            <p className="text-sm text-muted-foreground leading-relaxed mb-4">
              {recommendation.summary}
            </p>

            {recommendation.diagnosis.length > 0 && (
              <div className="flex flex-col gap-2">
                {recommendation.diagnosis.map((d, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-secondary/40"
                  >
                    <div className="flex items-center gap-2">
                      <div className="w-1.5 h-1.5 rounded-full bg-critical" />
                      <span className="text-xs font-semibold text-foreground">
                        {d.cause}
                      </span>
                      <span className="text-[10px] text-muted-foreground font-mono">
                        {d.percent}%
                      </span>
                    </div>
                    <span className="text-[10px] font-mono text-muted-foreground">
                      {d.evidence}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Actions */}
          <div className="lg:col-span-3">
            <h3 className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted-foreground mb-3">
              Recommended Actions
            </h3>
            <div className="flex flex-col gap-2.5">
              {recommendation.actions.map((action, i) => (
                <div
                  key={i}
                  className="flex items-start gap-3 p-4 rounded-xl border border-border/40 bg-secondary/20"
                >
                  <span className="flex items-center justify-center w-6 h-6 rounded-lg bg-primary/10 text-primary text-xs font-bold shrink-0">
                    {i + 1}
                  </span>
                  <p className="text-sm font-medium text-foreground leading-relaxed">{action}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
