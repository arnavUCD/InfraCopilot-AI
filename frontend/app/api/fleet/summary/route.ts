import { proxy } from "@/lib/backend";

export const dynamic = "force-dynamic";

export function GET() {
  return proxy("/fleet/summary");
}
