import { NextResponse, type NextRequest } from "next/server";

const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

/** Forward a GET to the FastAPI service, passing its status and body through. */
export async function proxy(path: string, request?: NextRequest) {
  const search = request?.nextUrl.search ?? "";
  try {
    const res = await fetch(`${BACKEND_URL}${path}${search}`, { cache: "no-store" });
    return NextResponse.json(await res.json(), { status: res.status });
  } catch {
    return NextResponse.json(
      { error: `Backend unreachable at ${BACKEND_URL}` },
      { status: 502 }
    );
  }
}
