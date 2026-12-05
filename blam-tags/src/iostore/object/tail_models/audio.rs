//! Sound tails: `USoundWave` and `UAkAudioEvent`.

use super::*;

/// One streamed audio chunk of a `USoundWave`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FStreamedAudioChunk` (SoundWave.h).
pub struct AudioChunk {
    pub flags: u32,
    pub bulk: InlineBulkPayload,
    pub data_size: i32,
    pub audio_data_size: i32,
    /// Written only when the chunk's flags say it is seekable.
    pub seek_offset_in_audio_frames: Option<i32>,
}

/// `USoundWave::Serialize` in a cooked, streaming build.
#[derive(Debug, Clone)]
/// Mirrors `USoundWave::Serialize` (SoundWave.cpp).
pub struct SoundWaveTail {
    pub flags: u32,
    pub cue_points: Vec<PropertyBlock>,
    pub compressed_data_guid: Guid,
    pub audio_format: FName,
    pub chunks: Vec<AudioChunk>,
}

impl SoundWaveTail {
    const SEEKABLE: u32 = 2;

    pub(super) fn read(r: &mut Reader, ctx: TailContext) -> Result<Self> {
        let flags = r.u32()?;
        if flags & 1 == 0 {
            bail!("uncooked SoundWave");
        }
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "CuePoints", r.o - 4)?
        };
        let mut cue_points = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            cue_points.push(read_struct(r, "SoundWaveCuePoint", ctx.usmap, super::super::limits::TOP)?);
        }
        let compressed_data_guid = {
            let mut g = Guid::default();
            g.serialize(r)?;
            g
        };
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "audio chunks", r.o - 4)?
        };
        // The format name comes *after* the chunk count, not before it.
        let audio_format = r.fname()?;
        let mut chunks = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let flags = r.u32()?;
            let bulk = InlineBulkPayload::read(r, ctx, "audio chunk")?;
            chunks.push(AudioChunk {
                flags,
                bulk,
                data_size: r.i32()?,
                audio_data_size: r.i32()?,
                seek_offset_in_audio_frames: (flags & Self::SEEKABLE != 0)
                    .then(|| r.i32())
                    .transpose()?,
            });
        }
        Ok(SoundWaveTail {
            flags,
            cue_points,
            compressed_data_guid,
            audio_format,
            chunks,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar, ctx: TailContext) -> Result<()> {
        // The reader refuses an uncooked SoundWave, so writing one would make
        // bytes it cannot read back.
        if self.flags & 1 == 0 {
            bail!("uncooked SoundWave");
        }
        ar.u32(&mut self.flags.to_owned())?;
        ar.i32(&mut (self.cue_points.len() as i32))?;
        let flat = flattened_schema("SoundWaveCuePoint", ctx.usmap)?;
        for b in &self.cue_points {
            write_block(ar, b, &flat, ctx.usmap)?;
        }
        self.compressed_data_guid.clone().serialize(ar)?;
        ar.i32(&mut (self.chunks.len() as i32))?;
        ar.fname(&mut self.audio_format.clone())?;
        for c in &self.chunks {
            ar.u32(&mut c.flags.to_owned())?;
            c.bulk.write(ar)?;
            ar.i32(&mut c.data_size.to_owned())?;
            ar.i32(&mut c.audio_data_size.to_owned())?;
            match (c.seek_offset_in_audio_frames, c.flags & Self::SEEKABLE != 0) {
                (Some(v), true) => ar.i32(&mut v.to_owned())?,
                (None, false) => {}
                _ => bail!("seek offset presence disagrees with the chunk flags"),
            }
        }
        Ok(())
    }
}

/// `UAkAudioEvent`'s tail: the localized cooked event data, then its durations
/// and attenuation radius.
#[derive(Debug, Clone)]
/// Mirrors `UAkAudioEvent::Serialize` (AkAudioEvent.cpp).
pub struct AkAudioEventTail {
    pub cooked_data: PropertyBlock,
    pub maximum_duration: f32,
    pub minimum_duration: f32,
    pub is_infinite: u32,
    pub max_attenuation_radius: f32,
}

impl AkAudioEventTail {
    pub fn read(r: &mut Reader, ctx: TailContext) -> Result<Self> {
        Ok(AkAudioEventTail {
            cooked_data: read_struct(r, "WwiseLocalizedEventCookedData", ctx.usmap, super::super::limits::TOP)?,
            maximum_duration: r.f32()?,
            minimum_duration: r.f32()?,
            is_infinite: r.u32()?,
            max_attenuation_radius: r.f32()?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar, ctx: TailContext) -> Result<()> {
        let flat = flattened_schema("WwiseLocalizedEventCookedData", ctx.usmap)?;
        write_block(ar, &self.cooked_data, &flat, ctx.usmap)?;
        ar.f32(&mut self.maximum_duration.to_owned())?;
        ar.f32(&mut self.minimum_duration.to_owned())?;
        ar.u32(&mut self.is_infinite.to_owned())?;
        ar.f32(&mut self.max_attenuation_radius.to_owned())
    }
}
