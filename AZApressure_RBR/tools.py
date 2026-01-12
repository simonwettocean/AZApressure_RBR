import numpy as np
import pandas as pd
import xarray as xr
from AZApressure_RBR import utilities
import logging
from scipy import stats, signal

_log = logging.getLogger(__name__)

def bootstrapping(xx, N, detrend=True):
    
    # detrend time series
    if detrend:
        xx = signal.detrend(xx,axis=0)
    
    if (len(xx) % 2) == 0:
        pass
    else:
        xx = xx[1:len(xx)]
    
    nsamp = N
    fxx = np.fft.fft(xx)
    # Modulus and argument
    afxx = np.abs(fxx); # the modulus will be retained
    
    nfft = len(fxx);
    
    rphase0 = 2*np.pi*np.random.randn(int(int((nfft)/2) -1),int(nsamp));  # randomization of the phase
    rphase = np.vstack((np.zeros((1,nsamp)), rphase0 ,np.zeros((1,nsamp)), -1*np.flipud(rphase0)));        
    # Now combine with modulus to et random series
    rfxx = np.exp(1j*rphase)*np.outer(afxx,np.ones(nsamp)); # The spectrum as a complex quantity with modulus and phase  
    rxx = np.fft.ifft(rfxx, axis=0)#, norm=None); # Inverse FFT to make timeseries from the generated spectrums    
    rxx = np.real_if_close(rxx, tol=1e5)
    
    return rxx

def correlation_s(yy, xx, rxx, N, detrend=True):
    
    # detrend time series
    if detrend:
        yy = signal.detrend(yy)
        xx = signal.detrend(xx)

    if (len(xx) % 2) == 0:
        pass
    else:
        xx = xx[1:len(xx)]
        
    if(len(yy) % 2) == 0:
        pass
    else:
        yy = yy[1:len(yy)]
    #CC = ma.corrcoef(xx,yy)[0,1];
    CC = stats.pearsonr(yy, xx)[0]
    
    if np.abs(CC) > 0.1:
        nsamp = N; # number of surrogates you want
        ccmat = np.empty((nsamp,1));# EDIT for performance
        ccmat[:] = np.nan
        for i in range(0,nsamp):
            ccmat[i] = stats.pearsonr(np.squeeze(yy),np.squeeze(rxx[:,i]))[0];
            #ccmat[i] = ma.corrcoef(np.squeeze(yy),np.squeeze(rxx[:,i]))[0,1];
            # SAM INFOS: For each random generated function rxx(:,i), we compute
            # zero-lag correlation between yy and rxx(:,i)
        
        # Probablility of random correlation
        nbig2 = np.sum(np.abs(ccmat) > np.abs(CC));
        CP = nbig2/nsamp;    
    else:
        CP = 1 # The associated significance is 100*(1-CP)
    return CC, CP

def bootstr_corr(ts1, ts2, lev, n, detrend=True, outp=True):
    
    if detrend:
        rxx = bootstrapping(ts1,n)
        corr, corr_signi = correlation_s(ts1,ts2,rxx,n)
    else:
        rxx = bootstrapping(ts1,n,detrend=False)
        corr, corr_signi = correlation_s(ts1,ts2,rxx,n,detrend=False)
    
    if outp:
        if (1-corr_signi) > (1-lev):
            print('r='+str(np.round(corr,2))+' is significant at the '+str(lev*100)+'% level')
        else:
            print('r='+str(np.round(corr,2))+' is NOT significant at the '+str(lev*100)+'% level')
        
    return corr, corr_signi

def fit_variable_with_linreg(ds_atmos_hourly, varname="dP1"):
    """
    Do a linear fit of a variable in the dataset.
    
    Parameters:
        ds_atmos_hourly (xarray.Dataset): Input dataset.
        varname (str): Name of the variable to fit. Default is "dP1".

    Returns:
        xarray.Dataset: Updated dataset with fitted variable.
    """

    # Extract time
    t = pd.to_datetime(ds_atmos_hourly['TIME'].values)

    # Convert to seconds
    t_rel = (t - t[0]).total_seconds()

    # Extract y
    y = ds_atmos_hourly['dP1'].values

    # Mask out NaNs for the fit
    mask = ~np.isnan(y)

    # Fit only the valid subset
    coef = np.polyfit(t_rel[mask], y[mask], 1)
    poly = np.poly1d(coef)

    # Allocate full-length output filled with NaN
    fit_full = np.full_like(y, np.nan, dtype=float)

    # Fill only valid positions
    fit_full[mask] = poly(t_rel[mask])

    # Store in dataset
    ds_atmos_hourly['dP1_fit'] = xr.DataArray(
        fit_full,
        coords={'TIME': ds_atmos_hourly['TIME']},
        dims=['TIME']
    )
    ds_atmos_hourly = ds_atmos_hourly.reset_coords(names='dP1_fit', drop=False)

    return ds_atmos_hourly


# def smooth_variable_with_polyfit(ds_AZA, varname="dP1", seqn=3, poly_degree=5):
#     """
#     Smooth a variable in the dataset by fitting a polynomial, removing outliers,
#     and re-fitting the polynomial.

#     Parameters:
#         ds_AZA (xarray.Dataset): Input dataset.
#         varname (str): Name of the variable to smooth. Default is "dP1".
#         seqn (int): Sequence number to filter the data. Default is 3.
#         poly_degree (int): Degree of the polynomial fit. Default is 5.

#     Returns:
#         xarray.Dataset: Updated dataset with smoothed variable and intermediate results.
#     """
#     # Filter the dataset for the given sequence number
#     if 'SEQUENCE_NUM' in ds_AZA:
#         ds_seq = ds_AZA.where(ds_AZA['SEQUENCE_NUM'] == seqn, drop=True)
#     else:
#         ds_seq = ds_AZA

#     # Extract the variable and time
#     time = ds_seq['TIME'].values
#     values = ds_seq[varname].values

#     # Fit the first polynomial
#     coeffs = np.polyfit(time.astype(float), values, poly_degree)
#     polyfit_values = np.polyval(coeffs, time.astype(float))
#     if 'SEQUENCE_NUM' in ds_AZA:
#         polyfit_values_long = np.full_like(ds_AZA['TIME'].values, np.nan, dtype=float)
#         polyfit_values_long[ds_AZA['SEQUENCE_NUM'].values == seqn] = polyfit_values
#     else:
#         polyfit_values_long = polyfit_values

#     # Calculate residuals and RMSE
#     residuals = values - polyfit_values
#     rmse = np.sqrt(np.mean(residuals**2))

#     # Identify outliers
#     outliers = np.abs(residuals) > 2 * rmse

#     # Exclude outliers in the first 50 days
#     first_50_days = time < (time[0] + np.timedelta64(50, 'D'))
#     outliers[first_50_days] = False

#     # Remove outliers
#     smoothed_values = values.copy()
#     smoothed_values[outliers] = np.nan

#     # Smooth values with a 3 point triangular filter
#     smoothed_values = np.interp(
#         time.astype(float),
#         time[~np.isnan(smoothed_values)].astype(float),
#         smoothed_values[~np.isnan(smoothed_values)]
#     )
#     smoothed_values = pd.Series(smoothed_values).rolling(window=3, center=True).apply(
#         lambda x: 0.25 * x[0] + 0.5 * x[1] + 0.25 * x[2] if len(x) == 3 else np.nan, raw=True
#     ).values
#     if 'SEQUENCE_NUM' in ds_AZA:
#         smoothed_values_long = np.full_like(ds_AZA['TIME'].values, np.nan, dtype=float)
#         smoothed_values_long[ds_AZA['SEQUENCE_NUM'].values == seqn] = smoothed_values
#     else:
#         smoothed_values_long = smoothed_values


#     # Re-fit the polynomial after removing outliers
#     valid_indices = ~np.isnan(smoothed_values)
#     coeffs2 = np.polyfit(time[valid_indices].astype(float), smoothed_values[valid_indices], poly_degree)
#     polyfit_values2 = np.polyval(coeffs2, time.astype(float))
#     if 'SEQUENCE_NUM' in ds_AZA:
#         polyfit_values_long2 = np.full_like(ds_AZA['TIME'].values, np.nan, dtype=float)
#         polyfit_values_long2[ds_AZA['SEQUENCE_NUM'].values == seqn] = polyfit_values2
#     else:
#         polyfit_values_long2 = polyfit_values2

#     # Add the first polynomial fit to the dataset
#     polyfit_name = f"{varname}_polyfit"
#     ds_AZA[polyfit_name] = (ds_AZA['TIME'].dims, polyfit_values_long)
#     ds_AZA[polyfit_name].attrs['description'] = f"Polynomial fit (degree={poly_degree}) of {varname}"
#     # Add polynomial coefficients and degree to attributes
#     ds_AZA[polyfit_name].attrs['coefficients'] = coeffs.tolist()
#     ds_AZA[polyfit_name].attrs['degree'] = poly_degree

#     # Add the second polynomial fit to the dataset
#     polyfit_name2 = f"{varname}_polyfit2"
#     ds_AZA[polyfit_name2] = (ds_AZA['TIME'].dims, polyfit_values_long2)
#     ds_AZA[polyfit_name2].attrs['description'] = f"Second polynomial fit (degree={poly_degree}) of {varname} after outlier removal"
#     # Add polynomial coefficients and degree to attributes
#     ds_AZA[polyfit_name2].attrs['coefficients'] = coeffs2.tolist()
#     ds_AZA[polyfit_name2].attrs['degree'] = poly_degree

#     # Add the smoothed variable to the dataset
#     smooth_name = f"{varname}_smooth"
#     ds_AZA[smooth_name] = (ds_seq['TIME'].dims, smoothed_values_long)
#     ds_AZA[smooth_name].attrs['description'] = f"Smoothed {varname} using polynomial fit with outlier removal and 3-point triangular filter"

#     return ds_AZA

def accel_timeseries_to_tilt(accx, accy, accz):
    """
    Based on code, provided by RBR.
    Convert 3-way acceleration time series to tilt angles in degrees.
    An upright position will yield accx = 0, accy = 0, accz = -1, resulting in tilt = 0 degrees.
    
    Parameters
    ----------
    accx, accy, accz : array_like
        Arrays of acceleration along X, Y, Z (same length).
    
    Returns
    -------
    pitch : ndarray
        Rotation around X-axis (deg)
    roll : ndarray
        Rotation around Y-axis (deg)
    tilt : ndarray
        Total tilt angle from vertical (deg)
    """
    accx, accy, accz = map(np.asarray, (accx, accy, accz))
    if not (accx.shape == accy.shape == accz.shape):
        raise ValueError("All input arrays must have the same shape")

    # Normalize
    norm = np.sqrt(accx**2 + accy**2 + accz**2)

    if np.isscalar(norm):
        if norm == 0:
            norm = np.nan
    else:
        norm[norm == 0] = np.nan

    # norm[norm == 0] = np.nan
    ax, ay, az = accx / norm, accy / norm, accz / norm

    # Compute angles in degrees
    pitch = np.degrees(np.arctan2(ax, np.sqrt(ay**2 + az**2)))
    roll  = np.degrees(np.arctan2(-ay, -az))
    tilt  = np.degrees(np.arccos(-az))  # total tilt angle from vertical

    return pitch, roll, tilt

def _calc_diff_var(ds, key1, key2, out_key):
    """
    General helper to compute difference between two variables with unit checking.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing the variables.
    key1 : str
        Name of the first variable (minuend).
    key2 : str
        Name of the second variable (subtrahend).
    out_key : str
        Name of the output difference variable.

    Returns
    -------
    xarray.Dataset
        The modified dataset with new variable added.

    Raises
    ------
    ValueError
        If units are missing or incompatible.
    """
    if not utilities.verify_units(ds[key1], ds[key2]):
        raise ValueError(f"Units of {key1} and {key2} do not match or are missing.")

    ds[out_key] = ds[key1] - ds[key2]
    ds[out_key].attrs["units"] = ds[key1].attrs.get("units", "unknown")
    ds[out_key].attrs["description"] = f"Difference of {key1} minus {key2}"
    return ds


def calculate_dP1(ds_AZA, key1="LOW_PRESSURE", key2="TRANSFER_PRESSURE"):
    """
    Calculate dP1 as the difference between LOW_PRESSURE and TRANSFER_PRESSURE.

    Parameters
    ----------
    ds_AZA : xarray.Dataset
        The dataset containing LOW_PRESSURE and TRANSFER_PRESSURE.
    key1 : str
        The name of the first variable.
    key2 : str
        The name of the second variable.

    Returns
    -------
    xarray.Dataset
        Dataset with new variable 'dP1'.
    """
    return _calc_diff_var(ds_AZA, key1, key2, "dP1")


def calc_pressure_diff(ds_pressure, ds_AZA):
    """
    Calculate both dP1 and dP2 and add them to the respective datasets.

    Parameters:
        ds_pressure (xarray.Dataset): The dataset containing TRANSFER_PRESSURE and AMBIENT_PRESSURE.
        ds_AZA (xarray.Dataset): The dataset containing LOW_PRESSURE and TRANSFER_PRESSURE.

    Returns:
        tuple: A tuple containing the updated ds_pressure and ds_AZA datasets.
    """
    ds_AZA = calculate_dP1(ds_AZA)
    ds_pressure = calculate_dP2(ds_pressure)
    ds_AZA = calculate_dP2(ds_AZA, "TRANSFER_PRESSURE", "AMBIENT_PRESSURE")
    return ds_pressure, ds_AZA