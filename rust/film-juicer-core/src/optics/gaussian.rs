//! Immutable coefficients for the shared scanner, grain and FIR DIR cache miss.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianKernelError {
    Radius,
    Sigma,
    Allocation,
}

impl std::fmt::Display for GaussianKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Radius => "Gaussian radius is outside 1..=2048 pixels",
            Self::Sigma => "Gaussian sigma must be finite and positive",
            Self::Allocation => "Gaussian weights allocation failed",
        })
    }
}

impl std::error::Error for GaussianKernelError {}

#[derive(Debug)]
pub struct GaussianKernel {
    radius: u32,
    sigma_px: f32,
    weights: Vec<f32>,
}

impl GaussianKernel {
    pub fn new(radius: u32, sigma_px: f32) -> Result<Self, GaussianKernelError> {
        if !(1..=2048).contains(&radius) {
            return Err(GaussianKernelError::Radius);
        }
        if !sigma_px.is_finite() || sigma_px <= 0.0 {
            return Err(GaussianKernelError::Sigma);
        }
        let count = (radius as usize)
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .filter(|n| n.checked_mul(size_of::<f32>()).is_some())
            .ok_or(GaussianKernelError::Allocation)?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(count)
            .map_err(|_| GaussianKernelError::Allocation)?;
        let sigma = f64::from(sigma_px);
        let s2 = sigma * sigma * 2.0;
        let mut sum = 0.0;
        for i in -(radius as i32)..=radius as i32 {
            let x = f64::from(i);
            let w = (-(x * x) / s2).exp();
            weights.push(w as f32);
            sum += w;
        }
        let reciprocal = if sum != 0.0 { 1.0 / sum } else { 0.0 };
        // Normalize the first-rounded samples using the unrounded f64 sum.
        for w in &mut weights {
            *w = (f64::from(*w) * reciprocal) as f32;
        }
        Ok(Self {
            radius,
            sigma_px,
            weights,
        })
    }

    pub fn radius(&self) -> u32 {
        self.radius
    }

    pub fn sigma_px(&self) -> f32 {
        self.sigma_px
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::native_capture;
    use serde_json::Value;

    #[test]
    fn active_domain_and_order() {
        let radius_cases = [("zero", 0), ("above-limit", 2049), ("max", u32::MAX)];
        let cases_ids: Vec<_> = IntoIterator::into_iter(radius_cases.iter().map(|(id, _)| *id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(
            !cases_ids.is_empty(),
            "empty case set: {}",
            "gaussian-invalid-radius"
        );
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            cases_remaining.len(),
            cases_count,
            "duplicate case IDs: {}",
            "gaussian-invalid-radius"
        );
        for (id, radius) in radius_cases {
            let case = AsRef::<str>::as_ref(&(id)).to_owned();
            assert_eq!(
                GaussianKernel::new(radius, f32::NAN).unwrap_err(),
                GaussianKernelError::Radius
            );
            assert!(
                cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
        let sigma_cases = [
            ("positive-zero", 0.0),
            ("negative-zero", -0.0),
            ("negative", -1.0),
            ("nan", f32::NAN),
            ("positive-infinity", f32::INFINITY),
            ("negative-infinity", f32::NEG_INFINITY),
        ];
        let cases_ids: Vec<_> = IntoIterator::into_iter(sigma_cases.iter().map(|(id, _)| *id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(
            !cases_ids.is_empty(),
            "empty case set: {}",
            "gaussian-invalid-sigma"
        );
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            cases_remaining.len(),
            cases_count,
            "duplicate case IDs: {}",
            "gaussian-invalid-sigma"
        );
        for (id, sigma) in sigma_cases {
            let case = AsRef::<str>::as_ref(&(id)).to_owned();
            assert_eq!(
                GaussianKernel::new(1, sigma).unwrap_err(),
                GaussianKernelError::Sigma
            );
            assert!(
                cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
        let kernel = GaussianKernel::new(2048, f32::from_bits(1)).unwrap();
        assert_eq!(kernel.weights().len(), 4097);
        assert_eq!(kernel.weights()[2048], 1.0);
        assert_eq!(kernel.weights().iter().filter(|&&w| w == 0.0).count(), 4096);
    }

    // Active radii in the manifest's coefficient-case order. Zero denotes a
    // captured inactive helper row, including invalid inputs with nonzero radius.
    // The inventory is shared by both platform payloads. The final 13 manifest
    // names belong to the production boundary and ABI probes.
    const LITERAL_RADII: [i32; 28] = [
        1, 3, 75, 2048, 2048, 1, 2, 3, 7, 75, 76, 127, 512, 2048, 75, 17, 31, 2048, 2048, 3, 3, 0,
        0, 0, 0, 0, 0, 0,
    ];
    // Scanner, grain and FIR DIR, one row per route.
    const ROUTE_RADII: [[i32; 40]; 4] = [
        [
            2, 4, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 3, 2, 1, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0,
            0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 5,
        ],
        [
            2, 4, 2, 2, 2, 1, 1, 0, 2, 1, 1, 0, 3, 2, 1, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0,
            0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 5,
        ],
        [
            2, 4, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 3, 2, 1, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5,
        ],
        [
            2, 4, 2, 2, 2, 1, 1, 0, 2, 1, 1, 0, 3, 2, 1, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5,
        ],
    ];

    fn compare_capture(captured: &Value, manifest: &Value) {
        let names = manifest["production_cases"].as_array().unwrap();
        assert_eq!(names.len(), 201);
        let radii = LITERAL_RADII
            .into_iter()
            .chain(ROUTE_RADII.into_iter().flatten());
        let mut expected_cases = Vec::new();
        let mut expected_primitives = Vec::new();
        for (name, radius) in names.iter().zip(radii) {
            let name = name.as_str().unwrap();
            let count = if radius == 0 {
                0
            } else {
                (2 * radius + 1) as usize
            };
            expected_cases.push((name, count));
            if radius > 0 {
                // The native producer samples both ends and -1, 0, +1 in
                // between, including repeated sample indices at radius one.
                expected_primitives.extend(
                    [-radius, -1, 0, 1, radius]
                        .into_iter()
                        .enumerate()
                        .map(|(query, sample)| (name, query, sample)),
                );
            }
        }
        assert_eq!(expected_cases.len(), 188);
        assert_eq!(manifest["case_count"], expected_cases.len());

        let mut compared_cases = Vec::new();
        let mut compared_primitives = Vec::new();
        let mut primitive_differences = 0;
        for case in captured["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let radius = case["radius"].as_i64().unwrap();
            let sigma_bits = case["sigma_bits"].as_u64().unwrap() as u32;
            let sigma = f32::from_bits(sigma_bits);
            let words = case["weights"].as_array().unwrap();
            assert_eq!(case["count"], words.len(), "{name}");
            if radius <= 0 || !sigma.is_finite() || sigma <= 0.0 {
                assert!(words.is_empty(), "{name}");
            } else {
                let kernel = GaussianKernel::new(radius as u32, sigma).unwrap();
                assert_eq!(kernel.radius(), radius as u32, "{name}");
                assert_eq!(kernel.sigma_px().to_bits(), sigma_bits, "{name}");
                assert_eq!(kernel.weights().len(), words.len(), "{name}");
                for (index, (actual, word)) in kernel.weights().iter().zip(words).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        word.as_u64().unwrap() as u32,
                        "{name} weight {index}"
                    );
                }
            }
            compared_cases.push((name, words.len()));

            for (query, primitive) in case["primitives"].as_array().unwrap().iter().enumerate() {
                let sample = i32::try_from(primitive["i"].as_i64().unwrap()).unwrap();
                let x = f64::from(sample);
                let s = f64::from(sigma);
                let argument = -(x * x) / (s * s * 2.0);
                assert_eq!(
                    argument.to_bits(),
                    primitive["argument"].as_u64().unwrap(),
                    "{name} query {query}"
                );
                // The f64 exp differences are diagnostic. The final f32
                // coefficient words above still compare exactly.
                primitive_differences +=
                    usize::from(argument.exp().to_bits() != primitive["exp"].as_u64().unwrap());
                compared_primitives.push((name, query, sample));
            }
        }
        expected_cases.sort_unstable();
        compared_cases.sort_unstable();
        assert_eq!(
            compared_cases, expected_cases,
            "Gaussian coefficient identities and counts"
        );
        let words: usize = compared_cases.iter().map(|&(_, count)| count).sum();
        assert_eq!(words, 22_895);
        assert_eq!(manifest["sample_words"], words);
        expected_primitives.sort_unstable();
        compared_primitives.sort_unstable();
        assert_eq!(expected_primitives.len(), 505);
        assert_eq!(
            compared_primitives, expected_primitives,
            "Gaussian primitive identities"
        );
        println!(
            "Gaussian compared cases: {}",
            serde_json::to_string(&compared_cases).unwrap()
        );
        println!(
            "Gaussian compared primitives: {}",
            serde_json::to_string(&compared_primitives).unwrap()
        );
        println!(
            "Gaussian comparison: {words} complete sample words; {primitive_differences} f64 exp differences"
        );
    }

    #[test]
    fn complete_native_capture() {
        let (manifest, captured) = native_capture::load(&native_capture::root("gaussian"));
        compare_capture(&captured, &manifest);
    }

    #[test]
    #[ignore = "explicit comparison with FJ_GAUSSIAN_NATIVE_CAPTURE"]
    fn external_native_capture() {
        let (manifest, _) = native_capture::load(&native_capture::root("gaussian"));
        let path = std::env::var_os("FJ_GAUSSIAN_NATIVE_CAPTURE")
            .expect("provide a complete Gaussian capture");
        let captured = native_capture::read(std::path::Path::new(&path));
        compare_capture(&captured, &manifest);
    }

    #[test]
    #[should_panic(expected = "Gaussian primitive identities")]
    fn omitted_primitive_is_rejected() {
        let (manifest, mut captured) = native_capture::load(&native_capture::root("gaussian"));
        captured["cases"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .pop()
            .unwrap();
        compare_capture(&captured, &manifest);
    }

    #[test]
    #[should_panic(expected = "Gaussian primitive identities")]
    fn wrong_primitive_identity_is_rejected() {
        let (manifest, mut captured) = native_capture::load(&native_capture::root("gaussian"));
        let queries = captured["cases"][0]["primitives"].as_array_mut().unwrap();
        // The two sample indices have identical argument and exp words.
        queries[4] = queries[0].clone();
        compare_capture(&captured, &manifest);
    }
}
