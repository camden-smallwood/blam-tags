// A triangle that covers the target, for the passes of the engine that read
// other targets at their own place. The coordinate is the target's: the rows of
// every target lie bottom first, so it runs up the picture. Index 2 and up are
// one corner, so a quad's indices draw it too.
void baboon_screen_vs(uint index : SV_VertexID, out float4 position : SV_Position, out float4 texcoord : TEXCOORD0)
{
	float2 corner = float2(index == 1 ? 3.0f : -1.0f, index >= 2 ? 3.0f : -1.0f);
	position = float4(corner, 0.0f, 1.0f);
	float2 uv = corner * 0.5f + 0.5f;
	texcoord = float4(uv, uv);
}
