import type { NextRequest } from "next/server";
import { proxy } from "@/lib/backend";

export function GET(request: NextRequest) {
  return proxy("/fleet/recommendations", request);
}
