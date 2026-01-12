# Based on https://github.com/voto-ocean-knowledge/votoutils/blob/main/votoutils/utilities/utilities.py
import re
import numpy as np

import logging

_log = logging.getLogger(__name__)


def verify_units(var1, var2):
    """
    Verify if the units of two variables are the same.

    Parameters:
        var1 (xarray.DataArray): The first variable.
        var2 (xarray.DataArray): The second variable.

    Returns:
        bool: True if the units are the same, False otherwise or if 'units' attribute is missing.
    """
    units1 = var1.attrs.get("units", None)
    units2 = var2.attrs.get("units", None)
    return units1 == units2 and units1 is not None


def netcdf_compliancer(ds):
    """
    Check for variables and attributes with empty string values in the dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to check.

    Returns
    -------
    None
    """
    # Find variables with empty string values
    empty_string_vars = {
        var: ds[var].values
        for var in ds.data_vars
        if (ds[var].dtype == object and (ds[var] == "").any())
    }

    # Print the variables with empty string values
    for var, values in empty_string_vars.items():
        _log.warning(f"Variable '{var}' has empty string values.")

    # Find attributes with empty string values
    empty_string_attrs = {
        attr: value for attr, value in ds.attrs.items() if value == ""
    }

    # Print the attributes with empty string values
    # for attr, value in empty_string_attrs.items():
    #    _log.warning(f"Attribute '{attr}' has an empty string value.")

    # Find attributes on variables with empty string values
    empty_string_attr_vars = {}
    for var in ds.data_vars:
        empty_attrs = {
            attr: value for attr, value in ds[var].attrs.items() if value == ""
        }
        if empty_attrs:
            empty_string_attr_vars[var] = empty_attrs

    # Print the variables and their attributes with empty string values
    # for var, attrs in empty_string_attr_vars.items():
    #    for attr, value in attrs.items():
    #        _log.warning(f"Variable '{var}' has attribute '{attr}' has an empty string value.")

    return empty_string_vars, empty_string_attrs, empty_string_attr_vars


def find_best_dtype(var_name, da):
    """
    Determines the most appropriate data type for a given variable based on its name and data array.

    Rules
    ------
    1. If the variable name contains "latitude" or "longitude" (case-insensitive), return `np.double`.
    2. If the variable name ends with "qc" (case-insensitive), return `np.int8`.
    3. If the variable name contains "time" (case-insensitive), return the input data type.
    4. If the variable name ends with "raw" or the input data type is an integer:
       - If the maximum value in the data array is less than 2^15, return `np.int16`.
       - If the maximum value in the data array is less than 2^31, return `np.int32`.
    5. If the input data type is `np.float64`, return `np.float32`.
    6. Otherwise, return the input data type.

    Parameters
    -----------
    var_name : str
        The name of the variable. This is used to infer the type based on naming conventions.
    da : xarray.DataArray
        The data array containing the variable's values and its current data type.

    Returns
    --------
    numpy.dtype
        The recommended data type for the variable.
    """

    input_dtype = da.dtype.type
    if "latitude" in var_name.lower() or "longitude" in var_name.lower():
        return np.double
    if var_name[-2:].lower() == "qc":
        return np.int8
    if "time" in var_name.lower():
        return input_dtype
    if var_name[-3:] == "raw" or "int" in str(input_dtype):
        if np.nanmax(da.values) < 2**16 / 2:
            return np.int16
        elif np.nanmax(da.values) < 2**32 / 2:
            return np.int32
    if input_dtype == np.float64:
        return np.float32
    return input_dtype


def set_best_dtype(ds):
    """
    Adjusts the data types of variables in an xarray Dataset to optimize memory usage
    while preserving data integrity. The function evaluates each variable's current
    data type and determines a more efficient data type, if applicable. It also updates
    attributes like `valid_min` and `valid_max` to match the new data type.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset whose variables' data types will be evaluated and potentially
        adjusted.

    Returns
    --------
    xarray.Dataset
        A new dataset with optimized data types for its variables, potentially saving
        memory space.

    Notes
    ------
    - If a variable's data type is changed to an integer type, NaN values are replaced
      with a fill value, and the `_FillValue` encoding is updated accordingly.
    - Logs the percentage of memory saved due to data type adjustments.
    - Relies on the helper functions `find_best_dtype` and `set_fill_value` to determine
      the optimal data type and appropriate fill value, respectively.
    - Logs debug messages for each variable whose data type is changed, including the
      original and new data types.
    - Logs an info message summarizing the overall memory savings.
    - Raises: Assumes that `find_best_dtype` and `set_fill_value` are defined elsewhere in the
      codebase.
    - Raises: Assumes that `_log` is a configured logger available in the current scope.
    """

    bytes_in = ds.nbytes
    for var_name in list(ds):
        da = ds[var_name]
        input_dtype = da.dtype.type
        new_dtype = find_best_dtype(var_name, da)
        for att in ["valid_min", "valid_max"]:
            if att in da.attrs.keys():
                da.attrs[att] = np.array(da.attrs[att]).astype(new_dtype)
        if new_dtype == input_dtype:
            continue
        _log.debug(f"{var_name} input dtype {input_dtype} change to {new_dtype}")
        da_new = da.astype(new_dtype)
        ds = ds.drop_vars(var_name)
        if "int" in str(new_dtype):
            fill_val = set_fill_value(new_dtype)
            da_new[np.isnan(da)] = fill_val
            da_new.encoding["_FillValue"] = fill_val
        ds[var_name] = da_new
    bytes_out = ds.nbytes
    _log.info(
        f"Space saved by dtype downgrade: {int(100 * (bytes_in - bytes_out) / bytes_in)} %",
    )
    return ds


def set_fill_value(new_dtype):
    """
    Calculate and return the maximum fill value for a given numeric data type.
    The function extracts the bit-width of the provided data type (e.g., int32, uint16)
    and computes the maximum value that can be represented by that type, assuming it
    is a signed integer type.

    Parameters
    ----------
    new_dtype : str
        A string representation of the data type (e.g., 'int32', 'uint16').

    Returns
    -------
    int
        The maximum fill value for the given data type.

    Raises
    ------
    ValueError: If the bit-width cannot be extracted from the provided data type string.
    """

    fill_val = 2 ** (int(re.findall(r"\d+", str(new_dtype))[0]) - 1) - 1
    return fill_val


def convert_float_to_int(ds):
    """
    Converts float variables in an xarray dataset to integer type if all values
    are sufficiently close to their integer representation.

    Parameters
    ----------
    ds : xarray.Dataset
        An xarray dataset containing variables to be checked and potentially converted.

    Returns
    -------
    None
        The dataset is modified in place, with applicable variables converted to integer type.
    """
    for var in ds.data_vars:
        # Check if the variable is of type float
        if np.issubdtype(ds[var].dtype, np.floating):
            # Check if all values are equal to their integer representation
            with np.errstate(invalid="ignore"):
                if np.all(
                    np.isclose(
                        ds[var].values, ds[var].values.astype(int), equal_nan=True
                    )
                ):

                    # Convert the variable to integer type
                    ds[var] = ds[var].astype(int)
                    _log.info(f"Converted {var} to integer type.")
    return ds
