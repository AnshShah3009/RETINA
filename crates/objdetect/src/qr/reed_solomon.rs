//! Reed-Solomon codes over GF(256) as QR codes use them (ISO/IEC 18004):
//! field polynomial `x^8 + x^4 + x^3 + x^2 + 1`, generator roots
//! `2^0, 2^1, ...`.

/// `EXP_LOG.0[i]` is `2^i` (two periods, so that sums of two logarithms need
/// no reduction), `EXP_LOG.1[v]` the logarithm of `v > 0`.
const EXP_LOG: ([u8; 510], [u8; 256]) = {
    let mut exp = [0u8; 510];
    let mut log = [0u8; 256];
    let mut v = 1u16;
    let mut i = 0;
    while i < 255 {
        exp[i] = v as u8;
        exp[i + 255] = v as u8;
        log[v as usize] = i as u8;
        v <<= 1;
        if v & 0x100 != 0 {
            v ^= 0x11d;
        }
        i += 1;
    }
    (exp, log)
};
static EXP: [u8; 510] = EXP_LOG.0;
static LOG: [u8; 256] = EXP_LOG.1;

fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    EXP[usize::from(LOG[usize::from(a)]) + usize::from(LOG[usize::from(b)])]
}

/// `a / b` for `b != 0`.
fn div(a: u8, b: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    EXP[usize::from(LOG[usize::from(a)]) + 255 - usize::from(LOG[usize::from(b)])]
}

/// `2^power` for `power < 510`.
fn exp(power: usize) -> u8 {
    EXP[power]
}

/// The value at `x` of the polynomial with `coefficients[i]` for `x^i`.
fn evaluate(coefficients: &[u8], x: u8) -> u8 {
    coefficients.iter().rev().fold(0, |sum, &c| mul(sum, x) ^ c)
}

/// The `count` error-correction codewords of `data`: the remainder of
/// `data * x^count` by the generator polynomial.
pub(super) fn check_codewords(data: &[u8], count: usize) -> Vec<u8> {
    // Generator without its leading 1, highest power first.
    let mut generator = vec![0u8; count];
    if let Some(last) = generator.last_mut() {
        *last = 1;
    }
    for i in 0..count {
        let root = exp(i % 255);
        for j in 0..count {
            generator[j] = mul(generator[j], root);
            if j + 1 < count {
                generator[j] ^= generator[j + 1];
            }
        }
    }
    let mut remainder = vec![0u8; count];
    for &byte in data {
        if count == 0 {
            break;
        }
        let factor = byte ^ remainder[0];
        remainder.rotate_left(1);
        remainder[count - 1] = 0;
        for (r, &g) in remainder.iter_mut().zip(&generator) {
            *r ^= mul(g, factor);
        }
    }
    remainder
}

/// Corrects up to `check / 2` wrong codewords of `block`, whose last `check`
/// codewords are the error-correction ones. Returns how many it changed, or
/// `None`, with `block` unchanged, when there are more errors than that.
pub(super) fn correct(block: &mut [u8], check: usize) -> Option<usize> {
    let n = block.len();
    if n > 255 || check > n {
        return None;
    }
    // Syndromes: the received polynomial at each generator root.
    let mut clean = true;
    let syndromes: Vec<u8> = (0..check)
        .map(|i| {
            let root = exp(i);
            let s = block.iter().fold(0, |sum, &c| mul(sum, root) ^ c);
            clean &= s == 0;
            s
        })
        .collect();
    if clean {
        return Some(0);
    }

    // Berlekamp-Massey: the shortest error locator `sigma` (lowest power
    // first) that generates the syndromes.
    let mut sigma = vec![1u8];
    let mut previous = vec![1u8];
    let (mut errors, mut gap, mut previous_discrepancy) = (0usize, 1usize, 1u8);
    for i in 0..check {
        let discrepancy = (0..=errors.min(sigma.len() - 1))
            .fold(0, |sum, j| sum ^ mul(sigma[j], syndromes[i - j]));
        if discrepancy == 0 {
            gap += 1;
            continue;
        }
        let factor = div(discrepancy, previous_discrepancy);
        let mut next = sigma.clone();
        next.resize(sigma.len().max(previous.len() + gap), 0);
        for (j, &p) in previous.iter().enumerate() {
            next[j + gap] ^= mul(factor, p);
        }
        if 2 * errors <= i {
            errors = i + 1 - errors;
            previous = sigma;
            previous_discrepancy = discrepancy;
            gap = 1;
        } else {
            gap += 1;
        }
        sigma = next;
    }
    if errors > check / 2 || sigma.iter().skip(errors + 1).any(|&c| c != 0) {
        return None;
    }
    sigma.resize(errors + 1, 0);

    // Chien search: position `p` from the block's end is wrong when `2^-p`
    // is a root of `sigma`.
    let positions: Vec<usize> = (0..n)
        .filter(|&p| evaluate(&sigma, exp((255 - p) % 255)) == 0)
        .collect();
    if positions.len() != errors {
        return None;
    }

    // Forney: `omega = syndromes * sigma mod x^check`; the error at `p` is
    // `X omega(1/X) / sigma'(1/X)` with `X = 2^p`.
    let omega: Vec<u8> = (0..check)
        .map(|i| (0..=i.min(errors)).fold(0, |sum, j| sum ^ mul(sigma[j], syndromes[i - j])))
        .collect();
    let mut magnitudes = Vec::with_capacity(errors);
    for &p in &positions {
        let inverse = exp((255 - p) % 255);
        // The derivative keeps the odd powers, one lower.
        let derivative = sigma
            .iter()
            .enumerate()
            .skip(1)
            .step_by(2)
            .fold(0, |sum, (j, &c)| {
                sum ^ mul(c, exp((255 - p) * (j - 1) % 255))
            });
        if derivative == 0 {
            return None;
        }
        magnitudes.push(mul(exp(p), div(evaluate(&omega, inverse), derivative)));
    }
    for (&p, &m) in positions.iter().zip(&magnitudes) {
        block[n - 1 - p] ^= m;
    }
    Some(errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard's worked example (ISO/IEC 18004 annex I): "01234567" in a
    /// version 1-M symbol.
    #[test]
    fn check_codewords_of_the_standard_example() {
        let data = [
            0x10, 0x20, 0x0c, 0x56, 0x61, 0x80, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11, 0xec, 0x11,
            0xec, 0x11,
        ];
        let want = [0xa5, 0x24, 0xd4, 0xc1, 0xed, 0x36, 0xc7, 0x87, 0x2c, 0x55];
        assert_eq!(check_codewords(&data, 10), want);
        assert!(check_codewords(&data, 0).is_empty());
        assert_eq!(check_codewords(&[], 3), [0, 0, 0]);
    }

    /// Every number of errors up to half the check codewords is corrected,
    /// wherever they are; one more is reported (or, rarely, taken for another
    /// codeword, which then differs from the original).
    #[test]
    fn corrects_up_to_half_the_check_codewords() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize
        };
        for (data, check) in [
            (1, 7),
            (16, 10),
            (19, 7),
            (9, 17),
            (118, 30),
            (225, 30),
            (4, 1),
        ] {
            let mut block: Vec<u8> = (0..data).map(|_| random() as u8).collect();
            block.extend(check_codewords(&block, check));
            for errors in 0..=check / 2 + 1 {
                for _ in 0..20 {
                    let mut damaged = block.clone();
                    let mut places = Vec::new();
                    while places.len() < errors {
                        let p = random() % damaged.len();
                        if !places.contains(&p) {
                            places.push(p);
                            damaged[p] ^= (random() % 255 + 1) as u8;
                        }
                    }
                    let before = damaged.clone();
                    match correct(&mut damaged, check) {
                        Some(found) if errors <= check / 2 => {
                            assert_eq!((found, &damaged), (errors, &block));
                        }
                        Some(_) => assert_ne!(damaged, block),
                        None => {
                            assert!(errors > check / 2, "{errors} of {data}+{check}");
                            assert_eq!(damaged, before);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_impossible_blocks() {
        assert_eq!(correct(&mut [], 0), Some(0));
        assert_eq!(correct(&mut [1, 2], 3), None);
        assert_eq!(correct(&mut [0; 256], 10), None);
        // No check codewords: nothing can be checked.
        assert_eq!(correct(&mut [1, 2], 0), Some(0));
    }
}
