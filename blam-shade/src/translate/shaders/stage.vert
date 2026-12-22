in vec3 a_position;
in vec3 a_normal;
in vec2 a_texcoord;
in vec3 a_tangent;
in vec3 a_binormal;
${inputs}out vec4 v_color0;
out vec4 v_color1;
out vec4 v_tc0;
out vec4 v_tc1;
out vec4 v_tc2;
out vec4 v_tc3;
out vec4 v_tc4;
out vec4 v_tc5;
out vec4 v_tc6;
out vec4 v_tc7;
out float v_fog;
uniform vec4 u_tint_facing;
uniform vec4 u_tint_glancing;
${pieces}void main() {
    vec3 position = a_position;
    vec3 normal_in = a_normal;
    vec3 tangent = a_tangent;
    vec3 binormal = a_binormal;
    ${pose}
    vec3 normal = length(normal_in) > 0.0001 ? normalize(normal_in) : vec3(0.0, 0.0, 1.0);
    vec3 uv = vec3(a_texcoord, 0.0);
    vec3 to_eye = baboon_draw_eye.xyz - position;
    float facing = max(dot(normal, normalize(to_eye)), 0.0);
    gl_Position = baboon_draw_view_projection * vec4(${drawn}, 1.0);
    v_color0 = u_tint_facing * facing + u_tint_glancing * (1.0 - facing);
    v_color1 = vec4(1.0);
    v_tc0 = vec4(0.0, 0.0, 0.0, 1.0);
    v_tc1 = v_tc0;
    v_tc2 = v_tc0;
    v_tc3 = v_tc0;
    v_tc4 = v_tc0;
    v_tc5 = v_tc0;
    v_tc6 = v_tc0;
    v_tc7 = v_tc0;
    v_fog = 1.0;
    ${outputs}
}
