use std::fmt;

pub(super) enum Value {
    Scalar(f64),
    OptionalScalar(Option<f64>),
    Pair((f64, f64)),
    Triple((f64, f64, f64)),
}

pub(super) struct DisplayColumns {
    decimals: usize,
    label_width: usize,
    first_width: usize,
    second_width: usize,
}

impl DisplayColumns {
    pub(super) fn new(
        f: &fmt::Formatter<'_>,
        sections: &[&[(&str, Value)]],
    ) -> Self {
        let mut columns = Self {
            decimals: f.precision().unwrap_or(6),
            label_width: 0,
            first_width: 0,
            second_width: 0,
        };
        for (label, value) in sections.iter().flat_map(|section| section.iter())
        {
            if matches!(value, Value::OptionalScalar(None)) {
                continue;
            }
            columns.label_width =
                columns.label_width.max(label.chars().count());
            if let Value::Pair((x, _)) | Value::Triple((x, _, _)) = value {
                columns.first_width =
                    columns.first_width.max(columns.signed(*x).len());
            }
            if let Value::Triple((_, y, _)) = value {
                columns.second_width =
                    columns.second_width.max(columns.signed(*y).len());
            }
        }

        columns
    }

    fn signed(&self, value: f64) -> String {
        let decimals = self.decimals;
        if value.is_sign_negative() {
            format!("{value:.decimals$e}")
        } else {
            format!(" {value:.decimals$e}")
        }
    }

    pub(super) fn write_entries(
        &self,
        f: &mut fmt::Formatter<'_>,
        entries: &[(&str, Value)],
    ) -> fmt::Result {
        let scalar_padding = if self.first_width == 0 { "" } else { " " };
        for (index, (label, value)) in entries
            .iter()
            .filter(|(_, value)| !matches!(value, Value::OptionalScalar(None)))
            .enumerate()
        {
            if index > 0 {
                writeln!(f)?;
            }
            write!(f, "{label:<width$} ", width = self.label_width)?;
            match value {
                Value::Scalar(value) | Value::OptionalScalar(Some(value)) => {
                    write!(f, "{scalar_padding}{}", self.signed(*value))?;
                }
                Value::OptionalScalar(None) => unreachable!(),
                Value::Pair((x, y)) => {
                    write!(
                        f,
                        "({:<first$}, {})",
                        self.signed(*x),
                        self.signed(*y),
                        first = self.first_width
                    )?;
                }
                Value::Triple((x, y, z)) => {
                    write!(
                        f,
                        "({:<first$}, {:<second$}, {})",
                        self.signed(*x),
                        self.signed(*y),
                        self.signed(*z),
                        first = self.first_width,
                        second = self.second_width,
                    )?;
                }
            }
        }

        Ok(())
    }
}
