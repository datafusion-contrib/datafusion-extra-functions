mod accumulator;

use accumulator::{ByAccumulator, Direction, supports_groups_key, try_groups_accumulator};
use datafusion::arrow::datatypes::{Field, FieldRef};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::utils::format_state_name;
use datafusion::logical_expr::{AggregateUDFImpl, GroupsAccumulator};
use datafusion::{arrow, common, error, functions_aggregate, logical_expr};
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

make_udaf_expr_and_func!(
    MaxByFunction,
    max_by,
    x y,
    "Returns the value of the first column corresponding to the maximum value in the second column.",
    max_by_udaf
);

#[derive(Eq, Hash, PartialEq)]
pub struct MaxByFunction {
    null_first: bool,
    signature: logical_expr::Signature,
}

impl fmt::Debug for MaxByFunction {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("MaxBy")
            .field("name", &self.name())
            .field("signature", &self.signature)
            .field("accumulator", &"<FUNC>")
            .finish()
    }
}

impl Default for MaxByFunction {
    fn default() -> Self {
        Self::new(true)
    }
}

impl MaxByFunction {
    pub fn new(null_first: bool) -> Self {
        Self {
            null_first,
            signature: logical_expr::Signature::user_defined(logical_expr::Volatility::Immutable),
        }
    }
}

fn get_min_max_by_result_type(
    input_types: &[arrow::datatypes::DataType],
) -> error::Result<Vec<arrow::datatypes::DataType>> {
    if input_types.len() != 2 {
        return common::exec_err!(
            "max_by/min_by requires exactly two arguments, got {}",
            input_types.len()
        );
    }
    match &input_types[0] {
        arrow::datatypes::DataType::Dictionary(_, dict_value_type) => {
            // x add checker, if the value type is complex data type
            let mut result = vec![dict_value_type.deref().clone()];
            // Preserve all other argument types
            result.extend_from_slice(&input_types[1..]);
            Ok(result)
        }
        _ => Ok(input_types.to_vec()),
    }
}

impl logical_expr::AggregateUDFImpl for MaxByFunction {
    fn name(&self) -> &str {
        "max_by"
    }

    fn signature(&self) -> &logical_expr::Signature {
        &self.signature
    }

    fn return_type(
        &self,
        arg_types: &[arrow::datatypes::DataType],
    ) -> error::Result<arrow::datatypes::DataType> {
        Ok(arg_types[0].to_owned())
    }

    fn accumulator(
        &self,
        acc_args: logical_expr::function::AccumulatorArgs,
    ) -> error::Result<Box<dyn logical_expr::Accumulator>> {
        by_accumulator(Direction::Max, "max_by", acc_args)
    }

    fn coerce_types(
        &self,
        arg_types: &[arrow::datatypes::DataType],
    ) -> error::Result<Vec<arrow::datatypes::DataType>> {
        get_min_max_by_result_type(arg_types)
    }

    fn simplify(&self) -> Option<logical_expr::function::AggregateFunctionSimplification> {
        let null_first = self.null_first;
        Some(Box::new(move |aggr_func, _| {
            if null_first
                && aggr_func.params.order_by.is_empty()
                && aggr_func.params.null_treatment.is_none()
            {
                return Ok(logical_expr::Expr::AggregateFunction(aggr_func));
            }
            rewrite_to_last_value(aggr_func, true, null_first)
        }))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> error::Result<Vec<FieldRef>> {
        Ok(by_state_fields(args))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        by_groups_supported(&args)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> error::Result<Box<dyn GroupsAccumulator>> {
        by_groups_accumulator(Direction::Max, "max_by", args)
    }
}

fn by_accumulator(
    direction: Direction,
    name: &str,
    acc_args: AccumulatorArgs,
) -> error::Result<Box<dyn logical_expr::Accumulator>> {
    if !acc_args.order_bys.is_empty() || acc_args.ignore_nulls {
        return common::internal_err!("native {name} does not support ORDER BY or IGNORE NULLS");
    }
    Ok(Box::new(ByAccumulator::try_new(
        direction,
        acc_args.return_field.data_type(),
        acc_args.expr_fields[1].data_type(),
    )?))
}

fn by_state_fields(args: StateFieldsArgs) -> Vec<FieldRef> {
    vec![
        Arc::new(Field::new(
            format_state_name(args.name, "value"),
            args.return_field.data_type().clone(),
            true,
        )),
        Arc::new(Field::new(
            format_state_name(args.name, "key"),
            args.input_fields[1].data_type().clone(),
            true,
        )),
    ]
}

fn by_groups_supported(args: &AccumulatorArgs) -> bool {
    !args.is_distinct
        && !args.ignore_nulls
        && args.order_bys.is_empty()
        && args.expr_fields.len() == 2
        && supports_groups_key(args.expr_fields[1].data_type())
}

fn by_groups_accumulator(
    direction: Direction,
    name: &str,
    args: AccumulatorArgs,
) -> error::Result<Box<dyn GroupsAccumulator>> {
    match try_groups_accumulator(
        direction,
        args.return_field.data_type(),
        args.expr_fields[1].data_type(),
    ) {
        Some(accumulator) => Ok(accumulator),
        None => common::internal_err!(
            "unsupported {name} key type {}",
            args.expr_fields[1].data_type()
        ),
    }
}

fn rewrite_to_last_value(
    mut aggr_func: logical_expr::expr::AggregateFunction,
    ascending: bool,
    null_first: bool,
) -> error::Result<logical_expr::Expr> {
    let mut order_by = aggr_func.params.order_by;
    let (second_arg, first_arg) = (
        aggr_func.params.args.remove(1),
        aggr_func.params.args.remove(0),
    );
    order_by.push(logical_expr::expr::Sort::new(
        second_arg, ascending, null_first,
    ));
    Ok(logical_expr::Expr::AggregateFunction(
        logical_expr::expr::AggregateFunction::new_udf(
            functions_aggregate::first_last::last_value_udaf(),
            vec![first_arg],
            aggr_func.params.distinct,
            aggr_func.params.filter,
            order_by,
            aggr_func.params.null_treatment,
        ),
    ))
}

make_udaf_expr_and_func!(
    MinByFunction,
    min_by,
    x y,
    "Returns the value of the first column corresponding to the minimum value in the second column.",
    min_by_udaf
);

#[derive(Eq, Hash, PartialEq)]
pub struct MinByFunction {
    null_first: bool,
    signature: logical_expr::Signature,
}

impl fmt::Debug for MinByFunction {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("MinBy")
            .field("name", &self.name())
            .field("signature", &self.signature)
            .field("accumulator", &"<FUNC>")
            .finish()
    }
}

impl Default for MinByFunction {
    fn default() -> Self {
        Self::new(true)
    }
}

impl MinByFunction {
    pub fn new(null_first: bool) -> Self {
        Self {
            null_first,
            signature: logical_expr::Signature::user_defined(logical_expr::Volatility::Immutable),
        }
    }
}

impl logical_expr::AggregateUDFImpl for MinByFunction {
    fn name(&self) -> &str {
        "min_by"
    }

    fn signature(&self) -> &logical_expr::Signature {
        &self.signature
    }

    fn return_type(
        &self,
        arg_types: &[arrow::datatypes::DataType],
    ) -> error::Result<arrow::datatypes::DataType> {
        Ok(arg_types[0].to_owned())
    }

    fn accumulator(
        &self,
        acc_args: logical_expr::function::AccumulatorArgs,
    ) -> error::Result<Box<dyn logical_expr::Accumulator>> {
        by_accumulator(Direction::Min, "min_by", acc_args)
    }

    fn coerce_types(
        &self,
        arg_types: &[arrow::datatypes::DataType],
    ) -> error::Result<Vec<arrow::datatypes::DataType>> {
        get_min_max_by_result_type(arg_types)
    }

    fn simplify(&self) -> Option<logical_expr::function::AggregateFunctionSimplification> {
        let null_first = self.null_first;
        Some(Box::new(move |aggr_func, _| {
            if null_first
                && aggr_func.params.order_by.is_empty()
                && aggr_func.params.null_treatment.is_none()
            {
                return Ok(logical_expr::Expr::AggregateFunction(aggr_func));
            }
            rewrite_to_last_value(aggr_func, false, null_first)
        }))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> error::Result<Vec<FieldRef>> {
        Ok(by_state_fields(args))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        by_groups_supported(&args)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> error::Result<Box<dyn GroupsAccumulator>> {
        by_groups_accumulator(Direction::Min, "min_by", args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion::arrow::array::{ArrayAccessor, ArrayRef, AsArray};
    use datafusion::common::ScalarValue;
    use datafusion::logical_expr::EmitTo;
    use datafusion::{arrow, datasource, error, prelude};
    use std::sync;

    const TEST_TABLE_NAME: &str = "types";
    const STRING_COLUMN_NAME: &str = "string";
    const DICTIONARY_COLUMN_NAME: &str = "dict_string";
    const INT64_COLUMN_NAME: &str = "int64";
    const FLOAT64_COLUMN_NAME: &str = "float64";

    const MIN_STRING_VALUE: &str = "a";
    const MID_STRING_VALUE: &str = "b";
    const MAX_STRING_VALUE: &str = "c";
    const MIN_FLOAT_VALUE: f64 = 0.25;
    const MID_FLOAT_VALUE: f64 = 0.5;
    const MAX_FLOAT_VALUE: f64 = 0.75;
    const MIN_INT_VALUE: i64 = -1;
    const MID_INT_VALUE: i64 = 0;
    const MAX_INT_VALUE: i64 = 1;
    const MIN_DICTIONARY_VALUE: &str = "a";
    const MID_DICTIONARY_VALUE: &str = "b";
    const MAX_DICTIONARY_VALUE: &str = "c";

    fn test_schema() -> sync::Arc<arrow::datatypes::Schema> {
        sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new(
                STRING_COLUMN_NAME,
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new_dictionary(
                DICTIONARY_COLUMN_NAME,
                arrow::datatypes::DataType::Int32,
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new(
                INT64_COLUMN_NAME,
                arrow::datatypes::DataType::Int64,
                false,
            ),
            arrow::datatypes::Field::new(
                FLOAT64_COLUMN_NAME,
                arrow::datatypes::DataType::Float64,
                false,
            ),
        ]))
    }

    fn test_data(
        schema: sync::Arc<arrow::datatypes::Schema>,
    ) -> Vec<arrow::record_batch::RecordBatch> {
        vec![
            arrow::record_batch::RecordBatch::try_new(
                schema,
                vec![
                    sync::Arc::new(arrow::array::StringArray::from(vec![
                        MID_STRING_VALUE,
                        MIN_STRING_VALUE,
                        MAX_STRING_VALUE,
                    ])),
                    sync::Arc::new(
                        vec![
                            Some(MID_DICTIONARY_VALUE),
                            Some(MIN_DICTIONARY_VALUE),
                            Some(MAX_DICTIONARY_VALUE),
                        ]
                        .into_iter()
                        .collect::<arrow::array::DictionaryArray<arrow::datatypes::Int32Type>>(),
                    ),
                    sync::Arc::new(arrow::array::Int64Array::from(vec![
                        MID_INT_VALUE,
                        MIN_INT_VALUE,
                        MAX_INT_VALUE,
                    ])),
                    sync::Arc::new(arrow::array::Float64Array::from(vec![
                        MID_FLOAT_VALUE,
                        MIN_FLOAT_VALUE,
                        MAX_FLOAT_VALUE,
                    ])),
                ],
            )
            .unwrap(),
        ]
    }

    fn test_ctx() -> datafusion::common::Result<prelude::SessionContext> {
        let schema = test_schema();
        let data = test_data(schema.clone());
        let table = datasource::MemTable::try_new(schema, vec![data])?;
        let ctx = prelude::SessionContext::new();
        ctx.register_table(TEST_TABLE_NAME, sync::Arc::new(table))?;
        Ok(ctx)
    }

    async fn extract_single_value<T, A>(df: prelude::DataFrame) -> error::Result<T>
    where
        A: arrow::array::Array + 'static,
        for<'a> &'a A: arrow::array::ArrayAccessor,
        for<'a> <&'a A as arrow::array::ArrayAccessor>::Item: Into<T>,
    {
        let results = df.collect().await?;
        let col = results[0].column(0);
        let v1 = col.as_any().downcast_ref::<A>().unwrap();
        let value = v1.value(0).into();
        Ok(value)
    }

    #[cfg(test)]
    mod max_by {

        use super::*;

        #[tokio::test]
        async fn test_max_by_string_int() -> error::Result<()> {
            let query = format!(
                "SELECT max_by({}, {}) FROM {}",
                STRING_COLUMN_NAME, INT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MAX_STRING_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_max_by_string_float() -> error::Result<()> {
            let query = format!(
                "SELECT max_by({}, {}) FROM {}",
                STRING_COLUMN_NAME, FLOAT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MAX_STRING_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_max_by_float_string() -> error::Result<()> {
            let query = format!(
                "SELECT max_by({}, {}) FROM {}",
                FLOAT64_COLUMN_NAME, STRING_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<f64, arrow::array::Float64Array>(df).await?;
            assert_eq!(result, MAX_FLOAT_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_max_by_int_string() -> error::Result<()> {
            let query = format!(
                "SELECT max_by({}, {}) FROM {}",
                INT64_COLUMN_NAME, STRING_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<i64, arrow::array::Int64Array>(df).await?;
            assert_eq!(result, MAX_INT_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_max_by_dictionary_int() -> error::Result<()> {
            let query = format!(
                "SELECT max_by({}, {}) FROM {}",
                DICTIONARY_COLUMN_NAME, INT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MAX_DICTIONARY_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_max_by_ignores_nulls() -> error::Result<()> {
            let query = r#"
                SELECT max_by(v, k)
                FROM (
                    VALUES
                        ('a', 1),
                        ('b', CAST(NULL AS INT)),
                        ('c', 2)
                ) AS t(v, k)
            "#;
            let df = ctx()?.sql(query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, "c", "max_by should ignore NULLs");
            Ok(())
        }

        fn ctx() -> error::Result<prelude::SessionContext> {
            let ctx = test_ctx()?;
            let max_by_udaf = MaxByFunction::default();
            ctx.register_udaf(max_by_udaf.into());
            Ok(ctx)
        }
    }

    #[cfg(test)]
    mod min_by {

        use super::*;

        #[tokio::test]
        async fn test_min_by_string_int() -> error::Result<()> {
            let query = format!(
                "SELECT min_by({}, {}) FROM {}",
                STRING_COLUMN_NAME, INT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MIN_STRING_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_string_float() -> error::Result<()> {
            let query = format!(
                "SELECT min_by({}, {}) FROM {}",
                STRING_COLUMN_NAME, FLOAT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MIN_STRING_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_float_string() -> error::Result<()> {
            let query = format!(
                "SELECT min_by({}, {}) FROM {}",
                FLOAT64_COLUMN_NAME, STRING_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<f64, arrow::array::Float64Array>(df).await?;
            assert_eq!(result, MIN_FLOAT_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_int_string() -> error::Result<()> {
            let query = format!(
                "SELECT min_by({}, {}) FROM {}",
                INT64_COLUMN_NAME, STRING_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<i64, arrow::array::Int64Array>(df).await?;
            assert_eq!(result, MIN_INT_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_dictionary_int() -> error::Result<()> {
            let query = format!(
                "SELECT min_by({}, {}) FROM {}",
                DICTIONARY_COLUMN_NAME, INT64_COLUMN_NAME, TEST_TABLE_NAME
            );
            let df = ctx()?.sql(&query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, MIN_DICTIONARY_VALUE);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_ignores_nulls() -> error::Result<()> {
            let query = r#"
                SELECT min_by(v, k)
                FROM (
                    VALUES
                        ('a', 1),
                        ('b', CAST(NULL AS INT)),
                        ('c', 2)
                ) AS t(v, k)
            "#;
            let df = ctx()?.sql(query).await?;
            let result = extract_single_value::<String, arrow::array::StringArray>(df).await?;
            assert_eq!(result, "a", "min_by should ignore NULLs");
            Ok(())
        }

        // The tests below call the accumulators directly, so they exercise the
        // native path regardless of what `simplify` does.
        fn args<'a>(
            schema: &'a arrow::datatypes::Schema,
            expr_fields: &'a [FieldRef],
        ) -> AccumulatorArgs<'a> {
            AccumulatorArgs {
                return_field: expr_fields[0].clone(),
                schema,
                ignore_nulls: false,
                order_bys: &[],
                is_reversed: false,
                name: "min_by",
                is_distinct: false,
                exprs: &[],
                expr_fields,
            }
        }

        fn fields(value: &ArrayRef, key: &ArrayRef) -> Vec<FieldRef> {
            vec![
                Arc::new(Field::new("v", value.data_type().clone(), true)),
                Arc::new(Field::new("k", key.data_type().clone(), true)),
            ]
        }

        fn ungrouped(value: ArrayRef, key: ArrayRef) -> error::Result<ScalarValue> {
            let schema = arrow::datatypes::Schema::empty();
            let fields = fields(&value, &key);
            let mut acc = MinByFunction::default().accumulator(args(&schema, &fields))?;
            acc.update_batch(&[value, key])?;
            acc.evaluate()
        }

        fn grouped(
            value: ArrayRef,
            key: ArrayRef,
            groups: &[usize],
            num_groups: usize,
        ) -> error::Result<ArrayRef> {
            let schema = arrow::datatypes::Schema::empty();
            let fields = fields(&value, &key);
            let udaf = MinByFunction::default();
            assert!(udaf.groups_accumulator_supported(args(&schema, &fields)));
            let mut acc = udaf.create_groups_accumulator(args(&schema, &fields))?;
            acc.update_batch(&[value, key], groups, None, num_groups)?;
            acc.evaluate(EmitTo::All)
        }

        fn strings(values: Vec<Option<&str>>) -> ArrayRef {
            Arc::new(arrow::array::StringArray::from(values))
        }

        fn ints(values: Vec<Option<i64>>) -> ArrayRef {
            Arc::new(arrow::array::Int64Array::from(values))
        }

        fn floats(values: Vec<Option<f64>>) -> ArrayRef {
            Arc::new(arrow::array::Float64Array::from(values))
        }

        #[test]
        fn test_min_by_native_int_key() -> error::Result<()> {
            let value = strings(vec![Some("a"), Some("b"), Some("c")]);
            let key = ints(vec![Some(3), Some(1), Some(2)]);
            assert_eq!(ungrouped(value, key)?, ScalarValue::from("b"));
            Ok(())
        }

        #[test]
        fn test_min_by_native_float_key() -> error::Result<()> {
            let value = ints(vec![Some(10), Some(20), Some(30)]);
            let key = floats(vec![Some(0.5), Some(0.25), Some(0.75)]);
            assert_eq!(ungrouped(value, key)?, ScalarValue::Int64(Some(20)));
            Ok(())
        }

        #[test]
        fn test_min_by_native_string_key() -> error::Result<()> {
            let value = floats(vec![Some(1.5), Some(2.5), Some(3.5)]);
            let key = strings(vec![Some("b"), Some("c"), Some("a")]);
            assert_eq!(ungrouped(value, key)?, ScalarValue::Float64(Some(3.5)));
            Ok(())
        }

        #[test]
        fn test_min_by_native_ignores_null_keys() -> error::Result<()> {
            let value = strings(vec![Some("a"), Some("b"), Some("c")]);
            let key = ints(vec![Some(2), None, Some(3)]);
            assert_eq!(ungrouped(value, key)?, ScalarValue::from("a"));
            Ok(())
        }

        #[test]
        fn test_min_by_native_all_null_keys() -> error::Result<()> {
            let value = strings(vec![Some("a"), Some("b")]);
            let key = ints(vec![None, None]);
            assert_eq!(ungrouped(value, key)?, ScalarValue::Utf8(None));
            Ok(())
        }

        #[test]
        fn test_min_by_native_merges_state() -> error::Result<()> {
            let schema = arrow::datatypes::Schema::empty();
            let value = strings(vec![Some("a"), Some("b")]);
            let key = ints(vec![Some(5), Some(4)]);
            let fields = fields(&value, &key);
            let udaf = MinByFunction::default();
            let mut first = udaf.accumulator(args(&schema, &fields))?;
            first.update_batch(&[value, key])?;
            let mut second = udaf.accumulator(args(&schema, &fields))?;
            second.update_batch(&[strings(vec![Some("c")]), ints(vec![Some(9)])])?;
            let state: Vec<ArrayRef> = first
                .state()?
                .iter()
                .map(|scalar| scalar.to_array())
                .collect::<error::Result<_>>()?;
            second.merge_batch(&state)?;
            assert_eq!(second.evaluate()?, ScalarValue::from("b"));
            Ok(())
        }

        #[test]
        fn test_min_by_native_grouped_int_key() -> error::Result<()> {
            let value = strings(vec![Some("a"), Some("b"), Some("c"), Some("d")]);
            let key = ints(vec![Some(3), Some(1), Some(2), None]);
            let result = grouped(value, key, &[0, 0, 1, 1], 2)?;
            let expected: ArrayRef = strings(vec![Some("b"), Some("c")]);
            assert_eq!(&result, &expected);
            Ok(())
        }

        #[test]
        fn test_min_by_native_grouped_float_key() -> error::Result<()> {
            let value = ints(vec![Some(1), Some(2), Some(3), Some(4)]);
            let key = floats(vec![Some(0.5), Some(0.25), None, None]);
            let result = grouped(value, key, &[0, 0, 1, 1], 2)?;
            let expected: ArrayRef = ints(vec![Some(2), None]);
            assert_eq!(&result, &expected);
            Ok(())
        }

        #[test]
        fn test_min_by_native_grouped_string_key() -> error::Result<()> {
            let value = floats(vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
            let key = strings(vec![Some("b"), Some("a"), Some("z"), Some("y")]);
            let result = grouped(value, key, &[1, 1, 0, 0], 2)?;
            let expected: ArrayRef = floats(vec![Some(4.0), Some(2.0)]);
            assert_eq!(&result, &expected);
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_grouped_sql() -> error::Result<()> {
            let query = r#"
                SELECT g, min_by(v, k) AS m
                FROM (
                    VALUES
                        (1, 'a', 3), (1, 'b', 1), (1, 'c', CAST(NULL AS INT)),
                        (2, 'x', CAST(NULL AS INT)), (2, 'y', 7), (2, 'z', 5)
                ) AS t(g, v, k)
                GROUP BY g ORDER BY g
            "#;
            let batches = ctx()?.sql(query).await?.collect().await?;
            let values = batches[0].column(1).as_string::<i32>();
            assert_eq!((values.value(0), values.value(1)), ("b", "z"));
            Ok(())
        }

        fn ctx() -> error::Result<prelude::SessionContext> {
            let ctx = test_ctx()?;
            let min_by_udaf = MinByFunction::default();
            ctx.register_udaf(min_by_udaf.into());
            Ok(ctx)
        }
    }

    /// Keys with nested nulls must order like an Arrow sort with nulls first,
    /// which is what the `last_value ... ORDER BY` rewrite uses.
    #[cfg(test)]
    mod nested_keys {

        use super::*;

        const NULL_FIRST: &str = "('null', NULL), ('one', 1), ('two', 2)";
        const NULL_LAST: &str = "('two', 2), ('one', 1), ('null', NULL)";
        const NULL_MIDDLE: &str = "('one', 1), ('null', NULL), ('two', 2)";

        fn ctx() -> error::Result<prelude::SessionContext> {
            let ctx = prelude::SessionContext::new();
            ctx.register_udaf(MaxByFunction::default().into());
            ctx.register_udaf(MinByFunction::default().into());
            Ok(ctx)
        }

        async fn run(function: &str, key: &str, rows: &str) -> error::Result<String> {
            let query = format!("SELECT {function}(v, {key}) FROM (VALUES {rows}) AS t(v, k)");
            let batches = ctx()?.sql(&query).await?.collect().await?;
            Ok(batches[0].column(0).as_string::<i32>().value(0).to_string())
        }

        async fn assert_picks(function: &str, key: &str, expected: &str) -> error::Result<()> {
            for rows in [NULL_FIRST, NULL_LAST, NULL_MIDDLE] {
                let result = run(function, key, rows).await?;
                assert_eq!(result, expected, "{function} over {key} with rows {rows}");
            }
            Ok(())
        }

        #[tokio::test]
        async fn test_min_by_struct_key_with_null_field() -> error::Result<()> {
            assert_picks("min_by", "named_struct('a', k)", "one").await
        }

        #[tokio::test]
        async fn test_max_by_struct_key_with_null_field() -> error::Result<()> {
            assert_picks("max_by", "named_struct('a', k)", "two").await
        }

        #[tokio::test]
        async fn test_min_by_list_key_with_null_element() -> error::Result<()> {
            assert_picks("min_by", "make_array(k)", "one").await
        }

        #[tokio::test]
        async fn test_max_by_list_key_with_null_element() -> error::Result<()> {
            assert_picks("max_by", "make_array(k)", "two").await
        }

        #[tokio::test]
        async fn test_by_struct_key_matches_last_value_rewrite() -> error::Result<()> {
            let key = "named_struct('a', k)";
            for (function, direction) in [("max_by", "ASC"), ("min_by", "DESC")] {
                let query = format!(
                    "SELECT last_value(v ORDER BY {key} {direction} NULLS FIRST) \
                     FROM (VALUES {NULL_FIRST}) AS t(v, k)"
                );
                let batches = ctx()?.sql(&query).await?.collect().await?;
                let expected = batches[0].column(0).as_string::<i32>().value(0).to_string();
                assert_eq!(
                    run(function, key, NULL_FIRST).await?,
                    expected,
                    "{function}"
                );
            }
            Ok(())
        }

        #[tokio::test]
        async fn test_by_struct_key_keeps_first_row_on_ties() -> error::Result<()> {
            let rows = "('first', 1), ('second', 1)";
            for function in ["min_by", "max_by"] {
                let result = run(function, "named_struct('a', k)", rows).await?;
                assert_eq!(result, "first", "{function} should keep the first tie");
            }
            Ok(())
        }

        #[tokio::test]
        async fn test_by_float_key_orders_nan_last() -> error::Result<()> {
            let rows = "('nan', CAST('NaN' AS DOUBLE)), ('one', 1.0), ('two', 2.0)";
            assert_eq!(run("max_by", "k", rows).await?, "nan");
            assert_eq!(run("min_by", "k", rows).await?, "one");
            let key = "named_struct('a', k)";
            assert_eq!(run("max_by", key, rows).await?, "nan");
            assert_eq!(run("min_by", key, rows).await?, "one");
            Ok(())
        }
    }
}
