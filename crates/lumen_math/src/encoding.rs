use glam::{Vec2, Vec3};

/// Cigolle et al. (JCGT 2014) octahedral unit-vector encoding into `[-1, 1]^2`.
///
/// Delivers ~0.0005 rad precision when stored in `snorm16x2` (`Rg16Float` / `u32`),
/// halving normal G-Buffer bandwidth compared to storing 3x `f32`.
#[inline]
pub fn oct_encode(n: Vec3) -> Vec2 {
    let n = n.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 < 1e-8 {
        return Vec2::ZERO;
    }
    let mut p = Vec2::new(n.x, n.y) / l1;
    if n.z < 0.0 {
        let sx = if p.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if p.y >= 0.0 { 1.0 } else { -1.0 };
        p = Vec2::new((1.0 - p.y.abs()) * sx, (1.0 - p.x.abs()) * sy);
    }
    p
}

/// Decodes an octahedral `[-1, 1]^2` vector back into a unit 3D normal.
#[inline]
pub fn oct_decode(e: Vec2) -> Vec3 {
    let mut v = Vec3::new(e.x, e.y, 1.0 - e.x.abs() - e.y.abs());
    if v.z < 0.0 {
        let sx = if v.x >= 0.0 { 1.0 } else { -1.0 };
        let sy = if v.y >= 0.0 { 1.0 } else { -1.0 };
        let old_x = v.x;
        v.x = (1.0 - v.y.abs()) * sx;
        v.y = (1.0 - old_x.abs()) * sy;
    }
    v.normalize_or_zero()
}

/// Packs two `[-1, 1]` floats into a `snorm16x2` `u32` (matches WGSL `pack2x16snorm`).
#[inline]
pub fn pack_snorm2x16(v: Vec2) -> u32 {
    let x = (v.x.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    let y = (v.y.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    (x as u32) | ((y as u32) << 16)
}

/// Unpacks a `snorm16x2` `u32` back into `[-1, 1]^2`.
#[inline]
pub fn unpack_snorm2x16(packed: u32) -> Vec2 {
    let x = (packed & 0xFFFF) as u16 as i16;
    let y = (packed >> 16) as u16 as i16;
    Vec2::new(
        (x as f32 / 32767.0).clamp(-1.0, 1.0),
        (y as f32 / 32767.0).clamp(-1.0, 1.0),
    )
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x3FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Encodes normalized 3D coordinates in `[0, 1]^3` into a 30-bit Z-order Morton code
/// for cache-coherent spatial hashing and LBVH construction.
#[inline]
pub fn morton3d_encode(p: Vec3) -> u32 {
    let c = (p.clamp(Vec3::ZERO, Vec3::ONE) * 1023.0).floor();
    let x = expand_bits_10(c.x as u32);
    let y = expand_bits_10(c.y as u32);
    let z = expand_bits_10(c.z as u32);
    x | (y << 1) | (z << 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octahedral_roundtrip_high_precision() {
        let samples = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.7, 0.65).normalize(),
            Vec3::new(-0.8, -0.2, -0.55).normalize(),
            Vec3::new(0.01, -0.99, -0.14).normalize(),
        ];
        for n in samples {
            let enc = oct_encode(n);
            let packed = pack_snorm2x16(enc);
            let dec = oct_decode(unpack_snorm2x16(packed));
            let err = n.distance(dec);
            assert!(err < 1e-3, "normal {n:?} decoded to {dec:?} (err={err})");
        }
    }

    #[test]
    fn morton3d_preserves_spatial_locality() {
        let a = morton3d_encode(Vec3::new(0.0, 0.0, 0.0));
        let b = morton3d_encode(Vec3::new(0.001, 0.001, 0.001));
        let c = morton3d_encode(Vec3::new(1.0, 1.0, 1.0));
        assert_eq!(a, 0);
        assert!(b < 16);
        assert_eq!(c, 0x3FFF_FFFF);
    }
}
