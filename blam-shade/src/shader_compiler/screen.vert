// `default_vs` of `screen.fx` for a triangle that covers the target: a
// `shader_screen` reads no vertices of its own. Index 2 and up are one corner,
// so a quad's indices draw it too. The coordinate runs down the picture from its
// top, twice, as the family's own stage passes it.
void baboon_screen_vs(uint index : SV_VertexID, out float4 position : SV_Position, out float4 texcoord : TEXCOORD0)
{
	float2 corner = float2(index == 1 ? 3.0f : -1.0f, index >= 2 ? 3.0f : -1.0f);
	position = float4(corner, 0.0f, 1.0f);
	float2 uv = float2(corner.x * 0.5f + 0.5f, 0.5f - corner.y * 0.5f);
	texcoord = float4(uv, uv);
}
