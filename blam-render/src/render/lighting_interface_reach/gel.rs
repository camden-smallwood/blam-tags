//! Reach's analytical light gel: a sky light's cloud shadow, its textures
//! for the GPU; which sky a light reads and `p_analytical_gel_xform` are the
//! engine's (`blam_sim::render::lighting_interface_reach::{gel_sky, gel_xform}`).

use std::sync::Arc;

use crate::render_methods::render_method_submit::MaterialTexture;

/// A level's gel: each scenario sky's cloud texture and `skies[0]`'s
/// cloud scale, speed and direction (degrees).
#[derive(Clone, Default)]
pub struct ReachGel {
    pub textures: Vec<Option<MaterialTexture>>,
    pub scale: f32,
    pub speed: f32,
    pub direction: f32,
}

impl std::fmt::Debug for ReachGel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReachGel")
            .field("textures", &self.textures.iter().map(Option::is_some).collect::<Vec<_>>())
            .field("scale", &self.scale)
            .field("speed", &self.speed)
            .field("direction", &self.direction)
            .finish()
    }
}

impl ReachGel {
    /// The gel texture a light of sky `sky` binds, if that sky has one.
    pub fn texture(&self, sky: u8) -> Option<&MaterialTexture> {
        self.textures.get(usize::from(sky)).and_then(Option::as_ref)
    }
}

/// The level's gel from its scenario's `skies`: each sky's `cloud texture`
/// (image 0, wrapped, trilinear), `skies[0]`'s scale, speed, direction
/// (scale 1, speed 0, direction 0 without skies).
pub fn reach_gel_load(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource, scenario: &blam_tags::TagFile, warnings: &mut Vec<String>) -> Arc<ReachGel> {
    use blam_sim::bitmaps::bitmap_images::read_gen3_bitmap;
    use blam_tags::bitmap::SamplerKind;
    let root = scenario.root();
    let mut out = ReachGel { scale: 1.0, ..ReachGel::default() };
    let Some(skies) = root.field("skies").and_then(|f| f.as_block()) else { return Arc::new(out) };
    let reader = crate::host::loader(host, source);
    for (k, sky) in skies.iter().enumerate() {
        if k == 0 {
            out.scale = sky.read_real("cloud scale").unwrap_or(0.0);
            out.speed = sky.read_real("cloud speed").unwrap_or(0.0);
            out.direction = sky.read_real("cloud direction").unwrap_or(0.0);
        }
        let texture = sky.read_tag_ref_with_group("cloud texture").map(|(_, path)| path).filter(|p| !p.is_empty()).and_then(|path| {
            let path = path.strip_suffix(".bitmap").unwrap_or(&path).to_owned();
            match read_gen3_bitmap(&reader, &path, 0, SamplerKind::Texture2D) {
                Some((image, _, _)) => Some(crate::render_methods::render_method_submit_halo2::image_texture(
                    &image,
                    blam_shade::interface::TextureKind::D2,
                    crate::rasterizer::rasterizer_sampler_state_cache::SamplerState::wrap(),
                )),
                None => {
                    warnings.push(format!("sky {k}: cloud texture {path} did not decode"));
                    None
                }
            }
        });
        out.textures.push(texture);
    }
    Arc::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the Reach kit: m50's sky names a cloud texture, which decodes
    /// (the gel its sky lights bind); forge_halo's names none, so its
    /// draws keep the white default (the control).
    #[test]
    fn m50_has_a_cloud_gel_and_forge_halo_none() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::HaloReach).unwrap_or_default();
        let definitions = blam_tags::test_kits::definitions_root();
        let source = blam_tags::tag_file_backends::TagSource::LooseFolder { root: tags.clone(), game: Some(GameId::HaloReach), definitions_root: definitions.clone() };
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::HaloReach, &tags, &definitions);
        let load = |scenario: &str| -> Option<Arc<ReachGel>> {
            let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
            if !file.exists() {
                blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
                return None;
            }
            let tag = provider.read_tag("scenario", scenario).expect(scenario);
            let mut warnings = Vec::new();
            let gel = reach_gel_load(&crate::host::test_host(), &source, &tag, &mut warnings);
            println!("{scenario}: {gel:?} {warnings:?}");
            assert!(warnings.is_empty(), "{scenario}: {warnings:?}");
            Some(gel)
        };
        let Some(m50) = load("levels\\solo\\m50\\m50") else { return };
        assert!(m50.textures.iter().any(Option::is_some), "m50's sky has a cloud texture");
        let Some(forge) = load("levels\\multi\\forge_halo\\forge_halo") else { return };
        assert!(forge.textures.iter().all(Option::is_none), "control: forge_halo's skies name no cloud texture");
    }

    /// With the Reach kit: the object imposters bind the cloud texture
    /// `render_object_imposters_begin` binds (`sub_18025AC70`, M
    /// haloreach.dll): m50's `skies[0]` `cloud texture`, read from the
    /// tag; forge_halo, whose sky names none, the white default (the
    /// control). The DX11 passes do not sample it (the translated
    /// interfaces declare no `k_ps_texture_cloud`).
    #[test]
    fn the_object_imposters_bind_the_first_skys_cloud_texture() {
        use blam_tags::game::GameId;
        use crate::render::render_objects_reach::imposters::ReachObjectImposters;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::HaloReach).unwrap_or_default();
        let definitions = blam_tags::test_kits::definitions_root();
        let source = blam_tags::tag_file_backends::TagSource::LooseFolder { root: tags.clone(), game: Some(GameId::HaloReach), definitions_root: definitions.clone() };
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::HaloReach, &tags, &definitions);
        let file = tags.join("levels/solo/m50/m50.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        for (scenario, named) in [("levels\\solo\\m50\\m50", true), ("levels\\multi\\forge_halo\\forge_halo", false)] {
            let tag = provider.read_tag("scenario", scenario).expect(scenario);
            let first = tag.root().field("skies").and_then(|f| f.as_block()).and_then(|skies| skies.element(0)).and_then(|sky| sky.read_tag_ref_with_group("cloud texture")).map(|(_, path)| path).filter(|path| !path.is_empty());
            println!("{scenario}: skies[0] cloud texture {first:?}");
            assert_eq!(first.is_some(), named, "{scenario}: its first sky's cloud texture");
            let mut warnings = Vec::new();
            let gel = reach_gel_load(&crate::host::test_host(), &source, &tag, &mut warnings);
            let imposters = ReachObjectImposters::default();
            assert!(imposters.cloud_texture().is_none(), "white before the level's gel is set");
            imposters.set_gel(&gel);
            let bound = imposters.cloud_texture().map(|t| t.key);
            assert_eq!(bound.is_some(), named, "{scenario}: the tag's texture, or the white default");
            // The texture bound is the level gel's decode of that sky's
            // `cloud texture` (`reach_gel_load`, `skies[k]` in order).
            assert_eq!(bound, gel.texture(0).map(|t| t.key.clone()), "{scenario}: skies[0]'s cloud texture is bound");
        }
    }
}
