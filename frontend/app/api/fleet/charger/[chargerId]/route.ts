import { proxy } from "@/lib/backend";

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ chargerId: string }> }
) {
  const { chargerId } = await params;
  return proxy(`/fleet/charger/${encodeURIComponent(chargerId)}`);
}
