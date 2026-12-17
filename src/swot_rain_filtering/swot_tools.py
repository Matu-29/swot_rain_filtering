# SWOT Tools #
# by Matu ####

import xarray as xr
import shapefile as shp 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import box
from shapely.wkt import loads  # In case your polygons are stored as WKT strings
import scipy 

from datetime import datetime
from tqdm import tqdm
from scipy.interpolate import griddata
from scipy.ndimage import binary_dilation

from pyproj import Transformer

import cartopy.crs as ccrs
import cartopy.feature as cfeature



# ##################
# font properties #
# ##################

import matplotlib.font_manager as fm
from pathlib import Path

font_regular = None
font_bold = None
font_regular_path = Path(__file__).resolve().parents[3] / ".fonts" / "times" / "times.ttf"
font_bold_path = Path(__file__).resolve().parents[3] / ".fonts" / "times" / "timesbd.ttf"
try:
    if font_regular_path.is_file() and font_bold_path.is_file():
        fm.fontManager.addfont(str(font_regular_path))
        fm.fontManager.addfont(str(font_bold_path))
        font_regular = fm.FontProperties(fname=str(font_regular_path))
        font_bold = fm.FontProperties(fname=str(font_bold_path))
        plt.rcParams["font.family"] = font_regular.get_name()
except Exception:
    pass



# ###############
# QUICK FORMAT #
# ###############

def _add_features(ax):
    ax.add_feature(cfeature.LAND, color="lightgrey", zorder=3)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, zorder=4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5, linestyle="--")
    gl.top_labels = gl.right_labels = False
    #ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())


SWOT_TIME_EPOCH = np.datetime64("2000-01-01T00:00:00", "ns")

def decode_swot_time(ds_swot):
    """
    Convert SWOT time to datetime64 if xarray did not decode it.
    L3 files have no 'units' attribute on time: values are float seconds since 2000-01-01 UTC.
    L2 files are already decoded by xarray (returned unchanged).
    """
    if np.issubdtype(ds_swot.time.dtype, np.datetime64):
        return ds_swot
    seconds = ds_swot.time.values.astype("float64")
    valid = np.isfinite(seconds)
    decoded = np.full(seconds.shape, np.datetime64("NaT", "ns"))
    decoded[valid] = SWOT_TIME_EPOCH + (seconds[valid] * 1e9).astype("timedelta64[ns]")
    attrs = {k: v for k, v in ds_swot.time.attrs.items() if k != "_FillValue"}
    ds_swot["time"] = (ds_swot.time.dims, decoded, attrs)
    return ds_swot


def quick_format_ds_swot(ds_swot, area = [-180, 180, -90, 90], already_flipped=False):
    lon_map_min, lon_map_max, lat_map_min, lat_map_max = [area[i] for i in range(4)]
    if not already_flipped:
        ds_swot.coords["longitude"] = (ds_swot.coords["longitude"] + 180) % 360 - 180

    mask = (ds_swot.longitude >= lon_map_min) & (ds_swot.longitude <= lon_map_max) & (ds_swot.latitude >= lat_map_min) & (ds_swot.latitude <= lat_map_max)
    ds_swot = ds_swot.where(mask, drop=False)

    #print(mask.any().item())
    #print(mask.sum().item())
    #ds_swot = ds_swot.where(ds_swot.notnull().any(dim=["num_pixels", "num_sides"]), drop=True) # on vire les rows où y a que des nan, mais on garde toutes les colonnes, sinon après c'est le zbeul pour s'y retrouver (on garde 69 valeurs en mode SWOT standard)

    t_ini_swot = np.nanmin(ds_swot.time.values)
    # Convert np.datetime64 to Python datetime
    t_ini_swot = t_ini_swot.astype('datetime64[s]').tolist()
    # Format the datetime object to desired string format
    t_ini_swot_formatted = t_ini_swot.strftime("%d/%m/%Y %H:%M:%S")
    
    t_end_swot = np.nanmax(ds_swot.time.values)
    # Convert np.datetime64 to Python datetime
    t_end_swot = t_end_swot.astype('datetime64[s]').tolist()
    # Format the datetime object to desired string format
    t_end_swot_formatted = t_end_swot.strftime("%d/%m/%Y %H:%M:%S")

    return ds_swot, t_ini_swot_formatted, t_end_swot_formatted
    
# ── SWOT opening & per-pass KaRIn mask helpers (from user workflow) ───────────

def open_swot(swot_nc_path, lon_map_min=-180, lon_map_max=180, lat_map_min=-90, lat_map_max=90):
    """
    Open a SWOT file and restrict it to the working area.
    Remaps longitude [0,360] → [-180,180] and drops all-NaN rows.
    """
    ds = xr.open_dataset(swot_nc_path)
    ds.coords['longitude'] = (ds.coords['longitude'] + 180) % 360 - 180
    mask = (ds.longitude >= lon_map_min) & (ds.longitude <= lon_map_max) & (ds.latitude  >= lat_map_min) & (ds.latitude  <= lat_map_max)
    #ds = ds.where(mask, drop=True)

    print(mask.any().item())
    print(mask.sum().item())
    # Drop rows that are entirely NaN (keeps all columns)
    ds = ds.where(ds.notnull().any(dim=["num_pixels", "num_lines"]), drop=True)
    
    return ds

###########################################
###########################################
####### S W O T   F I L T E R I N G #######
###########################################
###########################################
    

def find_swath_bands(swh, min_width=5):
    """
    First and last column (inclusive) of each contiguous band of columns holding data.

    A column holds data if it has at least one finite, non-zero value. The column
    mask is padded with an empty column on each side, so a band touching column 0
    or the last column is still found (this happens in some L3 files; in L2 the
    outer columns are always empty).
    Bands narrower than ``min_width`` columns are ignored: L3 files often have a
    few stray pixels in the nadir gap, which would otherwise be seen as a third band.
    Returns (start_idxs, end_idxs); normally 2 bands (left and right swath).
    """
    swh = np.asarray(swh, dtype=float)
    has_data = np.any(np.isfinite(swh) & (swh != 0), axis=0).astype(int)
    transitions = np.diff(np.concatenate(([0], has_data, [0]))) # np.diff(array) = array[1:] - array[:-1]
    start_idxs = np.where(transitions == 1)[0]
    end_idxs = np.where(transitions == -1)[0] - 1
    wide = (end_idxs - start_idxs + 1) >= min_width
    return start_idxs[wide], end_idxs[wide]


def format_ds_swot(ds_swot, lon_map_min, lon_map_max, lat_map_min, lat_map_max, scale_MAD=2.5, untrustable_hs=40, kernel_size_nan=7, step_to_crop_at_edges=2,remove_rain=True, coef_hs_untrustable = 0.3, window_size=60,native_filtering=True, already_flipped=False):
    if not already_flipped:
        ds_swot.coords['longitude'] = (ds_swot.coords['longitude'] + 180) % 360 - 180
    ## On réduit la zone de SWOT à celle de la région choisie
    ds_swot = ds_swot.where((ds_swot.longitude >= lon_map_min) & (ds_swot.longitude <= lon_map_max) & (ds_swot.latitude >= lat_map_min) & (ds_swot.latitude <= lat_map_max), drop=False)
    # L3 has no num_sides dimension: only use the dims present in the file
    row_dims = [d for d in ("num_pixels", "num_sides") if d in ds_swot.dims]
    ds_swot = ds_swot.where(ds_swot.notnull().any(dim=row_dims))# drop=True) # on vire les rows où y a que des nan, mais on garde toutes les colonnes, sinon après c'est le zbeul pour s'y retrouver (on garde 69 valeurs en mode SWOT standard) === update non sinon c'est relou
    
    ### Formatting swot track times for plots
    
    t_ini_swot = np.nanmin(ds_swot.time.values)
    # Convert np.datetime64 to Python datetime
    t_ini_swot = t_ini_swot.astype('datetime64[s]').tolist()
    # Format the datetime object to desired string format
    t_ini_swot_formatted = t_ini_swot.strftime("%d/%m/%Y %H:%M:%S")
    
    t_end_swot = np.nanmax(ds_swot.time.values)
    # Convert np.datetime64 to Python datetime
    t_end_swot = t_end_swot.astype('datetime64[s]').tolist()
    # Format the datetime object to desired string format
    t_end_swot_formatted = t_end_swot.strftime("%d/%m/%Y %H:%M:%S")


    ###########################################
    ###########################################
    ####### S W O T   F I L T E R I N G #######
    ###########################################
    ###########################################
    
    #####################################################################
    # FILTERING BAD QUALITY FLAGS, RAIN & UNTRUSTABLE HS (if necessary) #
    #####################################################################    
    
    # Correction des valeurs de HS de mauvaise qualité
    if native_filtering:
        if "swh_karin_qual" in ds_swot:
            ds_swot = ds_swot.where(ds_swot.swh_karin_qual == 0)
        else:
            # L3: quality filtering was already applied upstream, no flag in the file
            print("[INFO] swh_karin_qual not found: skipping native filtering (already applied in L3)")
    if remove_rain:
        # On retire les zones de pluie
        ds_swot = ds_swot.where(ds_swot.rain_flag == 0)
    # Hs bizarres
    ds_swot = ds_swot.where(ds_swot.swh_karin <= untrustable_hs) 

    #################################################################
    # FILTERING UNFILTERED RAIN OR BUMPS IN HS CLEARLY NOT PHYSICAL #
    #################################################################

    start_idxs, end_idxs = find_swath_bands(ds_swot.swh_karin.values)
    if len(start_idxs) != 2:
        print(f"[WARN] {len(start_idxs)} swath band(s) found instead of 2 "
              f"(start={start_idxs.tolist()}, end={end_idxs.tolist()}) for {t_ini_swot} --- {t_end_swot}")

    ### Print the corresponding values 
    #print("Start values:", summed_columns_zero_or_non_zero[start_idxs])
    #print("End values:", summed_columns_zero_or_non_zero[end_idxs])
    #print("Start indices:", start_idxs)
    #print("End indices:", end_idxs)

    swh_karin_raw =  ds_swot.swh_karin.values.copy()
    swh_karin_clean = np.nan*np.ones(swh_karin_raw.shape)

    #window_size = 100 # km
    W = window_size // 2 # 50, mais comme les pixels sont séparés de 2 km, ça revient à window size

    #if W > swh_karin_raw.shape[0]:
    #    W = swh_karin_raw.shape[0] # pour être sûr que ça plante pas quand on calcule les médianes en boucle for
    
    # On calcule les diff selon x ou selon y, avec algo de différence centrée - comme on a 2km de résolution, et qu'on prend -1 , +1, ça fait du 2dx = 2dy = 4 km)
    swh_karin_diff_x = np.nan*np.ones(swh_karin_raw.shape)
    swh_karin_diff_y = np.nan*np.ones(swh_karin_raw.shape)
    
    # Across-track differences inside each swath band (never across the nadir gap)
    for start, end in zip(start_idxs, end_idxs):
        swh_karin_diff_x[:, start + 1 : end - 1] = swh_karin_raw[:, start + 2 : end] - swh_karin_raw[:, start : end - 2]
    swh_karin_diff_y[1:-1,:] = swh_karin_raw[2:,:] - swh_karin_raw[:-2,:]

    nlines = swh_karin_raw.shape[0]
    
    for i in range(nlines):
        i0 = max(0, i - W)
        i1 = min(nlines, i + W + 1)

        local_window = swh_karin_raw[i0:i1, :]

        # Skip empty windows (e.g. after bulldozer mask) — avoids All-NaN
        # nanmedian warnings and wasted work on every along-track row.
        if not np.isfinite(local_window).any():
            continue

        hsmed = np.nanmedian(local_window)

        local_mad = np.nanmedian(np.abs(local_window - hsmed))

        if np.isnan(hsmed) or np.isnan(local_mad):
            continue

        mask_x = np.abs(swh_karin_diff_x[i, :]) >= scale_MAD*local_mad # n fois le MAD, genre 3*MAD # avant: coef_hs_untrustable * hsmed
        mask_y = np.abs(swh_karin_diff_y[i, :]) >= scale_MAD*local_mad # n fois le MAD, genre 3*MAD # avant: coef_hs_untrustable * hsmed
    
        suspect_values_mask = mask_x | mask_y
        suspect_values_mask = (suspect_values_mask) & (np.abs(swh_karin_raw[i, :]) > 1.5) # > 1.5 m car la pluie a juste tendance à augmenter le Hs, pas à le diminuer
        
        #print(np.abs(swh_karin_raw[i, :]) > 1)
        # ==> ainsi on garde les effets de côte
        
        swh_karin_clean[i, :] = np.where(~suspect_values_mask,swh_karin_raw[i, :],np.nan)
        
    
    ds_swot["swh_karin_clean_step_1"] = (("num_lines", "num_pixels"), swh_karin_clean) # tout propre - ou presque: il reste des "îlots" de valeurs cheloues
    
    swh_karin_clean_encore_plus = remove_islands(swh_karin_clean, min_size=50, connectivity=1, copy=True) # youpi, c'est vla propre
    ds_swot["swh_karin_fully_cleaned"] = (("num_lines", "num_pixels"), swh_karin_clean_encore_plus) 

    ds_swot["dHsdx"] =  (("num_lines", "num_pixels"), swh_karin_diff_x/4) # gradient en m/km
    ds_swot["dHsdy"] =  (("num_lines", "num_pixels"), swh_karin_diff_y/4) # gradient en m/km
    
    extending_nan_clusters = False
    
    if extending_nan_clusters: # This is not used anymore, since the dHs/ds filtering works better
        #################################################################
        # EXTENDING NAN CLUSTERS WHILE PREVENTING NAN EDGES PROPAGATION #
        #################################################################
        
        # Step 1: Get 2D base mask from swh_karin
        base_mask = np.isnan(ds_swot.swh_karin.values)  # shape: (275, 69)
        
        # This is for preventing any narrowing of the swath when applying the coarser nan filter: we set False, so binary_dilatation will think there is no nan in the edges, and won't propagate it - but we already filtered out those values in swh_karin before, with the   flags, so no issue
        if len(start_idxs) >= 2: # On a les deux fauchées qui coupent une IW, donc y a bien deux start et deux end - ou alors, si on est à plus de 2, c'est qu'il y a des bandes de full 0 ou nan en plus, comme en Inde le 17/05/2024
            base_mask[:, 0:start_idxs[0]] = False
            base_mask[:, end_idxs[0] + 1 : start_idxs[1]] = False
            base_mask[:, end_idxs[-1] + 1 :] = False
        elif len(start_idxs) == 1: # on a qu'une seule fauchée qui coupe la IW, donc un seul start et un seul end
            base_mask[:,0:start_idxs[0]] = False
            base_mask[:, end_idxs[0] + 1 :] = False
    
        elif len(start_idxs) == 0: # la IW a du couper la fauchée à son extrémité, on est déjà dans les nan
            base_mask[:,:] = False
            
            
        # Step 2: Expand NaNs using binary dilation (3x3 neighborhood)
        dilated_mask = binary_dilation(base_mask, structure=np.ones((kernel_size_nan, kernel_size_nan)))  # shape: (275, 69)
        # Step 3: Apply mask to swh_karin only
        swh_karin_masked = ds_swot.swh_karin.where(~dilated_mask)
        # Replace the original variable in the dataset
        ds_swot["swh_karin"] = swh_karin_masked
    
    
    ###################################
    # REMOVING THE EDGES OF THE SWATH #
    ###################################

    swh_karin_raw =  ds_swot.swh_karin.values.copy()
    swh_karin_clean =  ds_swot["swh_karin_clean_step_1"].values.copy()
    swh_karin_clean_encore_plus = ds_swot["swh_karin_fully_cleaned"].values.copy()
    
    ds_swot["swh_karin_raw"] = (("num_lines", "num_pixels"), swh_karin_raw)

    
    if len(start_idxs) >= 2: # On a les deux fauchées qui coupent une IW, donc y a bien deux start et deux end
        swh_karin_raw[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_raw[:,end_idxs[-1] + 1 - step_to_crop_at_edges :] = np.nan
    elif len(start_idxs) == 1: # on a qu'une seule fauchée qui coupe la IW, donc un seul start et un seul end
        swh_karin_raw[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_raw[:,end_idxs[0] + 1 - step_to_crop_at_edges :] = np.nan

    if len(start_idxs) >= 2: # On a les deux fauchées qui coupent une IW, donc y a bien deux start et deux end
        swh_karin_clean[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_clean[:,end_idxs[-1] + 1 - step_to_crop_at_edges :] = np.nan
    elif len(start_idxs) == 1: # on a qu'une seule fauchée qui coupe la IW, donc un seul start et un seul end
        swh_karin_clean[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_clean[:,end_idxs[0] + 1 - step_to_crop_at_edges :] = np.nan

    if len(start_idxs) >= 2: # On a les deux fauchées qui coupent une IW, donc y a bien deux start et deux end
        swh_karin_clean_encore_plus[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_clean_encore_plus[:,end_idxs[-1] + 1 - step_to_crop_at_edges :] = np.nan
    elif len(start_idxs) == 1: # on a qu'une seule fauchée qui coupe la IW, donc un seul start et un seul end
        swh_karin_clean_encore_plus[:,: start_idxs[0] + step_to_crop_at_edges] = np.nan
        swh_karin_clean_encore_plus[:,end_idxs[0] + 1 - step_to_crop_at_edges :] = np.nan

    #print(np.nansum(swh_karin_raw,axis=0) != 0)
    #print(np.nansum(ds_swot.swh_karin.values,axis=0) != 0)
    
    ds_swot["swh_karin_clean_step_1"] = (("num_lines", "num_pixels"), swh_karin_clean)
    ds_swot["swh_karin_fully_cleaned"] = (("num_lines", "num_pixels"), swh_karin_clean_encore_plus)
    ds_swot["swh_karin"] = (("num_lines", "num_pixels"), swh_karin_clean_encore_plus)
    ds_swot["fine_scale_filter"] = (("num_lines", "num_pixels"), (np.isnan(swh_karin_clean_encore_plus)).astype(int))

    return ds_swot, t_ini_swot_formatted, t_end_swot_formatted


# #################
# IMERG Colormap #
# #################

imerg_colors = [
    (0.076, 0.206, 0.112),
    (0.000, 0.490, 0.162),
    (0.000, 0.591, 0.236),
    (0.235, 0.740, 0.060),
    (0.603, 0.839, 0.000),
    (0.893, 0.893, 0.000),
    (0.941, 0.695, 0.000),
    (0.942, 0.386, 0.000),
    (0.855, 0.000, 0.000),
    (0.374, 0.060, 0.066)
]

from matplotlib.colors import ListedColormap, BoundaryNorm

imerg_levels = [0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 50]

imerg_cmap = ListedColormap(imerg_colors)
imerg_norm = BoundaryNorm(imerg_levels, imerg_cmap.N)


def plot_L3_swot_variable(ds_swot, var = "rain_rate_itu", area = [-180, 180, -90, 90], title="Insert_title", Lx=12, title_fontsize = 24, fontsize=16, shrink=0.7, x_swot = 0.435, y_swot = 0.89, x_title=0.5, y_title=1.03, aspect = 15, pad = 0.05, cmap = imerg_cmap, norm = imerg_norm, levels = imerg_levels, already_flipped=False):

    lon_map_min, lon_map_max, lat_map_min, lat_map_max = [area[i] for i in range(4)]
    
    ds_swot, t_ini_swot_formatted, t_end_swot_formatted = quick_format_ds_swot(ds_swot, area, already_flipped=already_flipped)
    
    
    Lx, Ly = geoscale_fig(lon_map_min, lon_map_max, lat_map_min, lat_map_max, Lx=Lx)
    plt.rcParams.update({'font.size': fontsize})  
    fig, ax = plt.subplots(1, 1, figsize=(Lx,Ly), subplot_kw={"projection": ccrs.Mercator()}, constrained_layout=True)

        
    #proj = ccrs.LambertConformal(central_longitude=(lon_map_min+lon_map_max)/2, central_latitude=(lat_map_min+lat_map_max)/2)
    #fig, ax = plt.subplots(subplot_kw={'projection': proj})
    
    #ratio = Ly / Lx
    #ax.set_box_aspect(ratio)
    #fig, ax = plt.subplots(1, 1, subplot_kw={"projection": ccrs.PlateCarree()}, constrained_layout=True)
    
    ax.set_extent([lon_map_min, lon_map_max, lat_map_min, lat_map_max], crs=ccrs.PlateCarree())
    #plt.xlim(lon_map_min, lon_map_max)
    #plt.ylim(lat_map_min, lat_map_max)
    ds_swot[var].plot(x="longitude", y="latitude", cmap=cmap, norm=norm, cbar_kwargs={"ticks": levels,        
                                                                                      "shrink": shrink,       # Réduit la hauteur de la colorbar (0-1)
                                                                                      "aspect": aspect,        # Ajuste le ratio largeur/hauteur
                                                                                      "pad": pad,
                                                                                      "extend": "neither"}, transform=ccrs.PlateCarree())           # Espace entre la colorbar et le plot

    _add_features(ax)
    ax.set_xlabel("Longitude [°]")
    ax.set_ylabel("Latitude [°]")
    ax.set_title(title, fontsize=title_fontsize,  weight='bold', family=font_regular.get_name(), x=x_title, y=y_title) # fontproperties=font_bold)
    ax.grid()
    fig.text(x=x_swot, y=y_swot, s="Start SWOT: {} --- End SWOT: {} \n ".format(
    t_ini_swot_formatted,
    t_end_swot_formatted),
    ha='center')

    return fig, ax


def plot_cmems_quiver(ax, ds_cmems, area, scale=30, step=1): 
    lon_map_min, lon_map_max, lat_map_min, lat_map_max = [area[i] for i in range(4)]
    ds_cmems = ds_cmems.sel(longitude = slice(lon_map_min, lon_map_max), latitude = slice(lat_map_min, lat_map_max))

    # Extraire les données pour depth=0
    lon = ds_cmems.longitude.values
    lat = ds_cmems.latitude.values
    uo = ds_cmems.uo.isel(depth=0).values
    vo = ds_cmems.vo.isel(depth=0).values
    
    step = step  
    ax.quiver(
        lon[::step], lat[::step],  
        uo[::step, ::step], vo[::step, ::step],  
        scale=scale,  
        color="black",
        label="CMEMS geostrophic streamlines", 
        transform=ccrs.PlateCarree()  
    )
    
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="upper right")

    return ax


# ##########
# PLOT HS #
# ##########

def plot_swh_nadir(ds_swot, fig=None, ax=None, vmin=0, vmax=8,s=20):
    if not (fig or ax):
        fig, ax = plt.subplots(1, 1, figsize=(10, 10), subplot_kw={"projection": ccrs.Mercator()}, constrained_layout=True)
    lat_nadir = ds_swot.latitude.isel(num_pixels=33).values
    lon_nadir = ds_swot.longitude.isel(num_pixels=33).values
    ax.scatter(lon_nadir, lat_nadir, c=ds_swot.swh_nadir_altimeter.values[:,33], vmin=vmin, vmax=vmax, cmap='turbo', marker="^", s=s, transform=ccrs.PlateCarree())
    ax.scatter(lon_nadir[len(lon_nadir)//2], lat_nadir[len(lon_nadir)//2], c=ds_swot.swh_nadir_altimeter.values[len(lon_nadir)//2,33], vmin=vmin, vmax=vmax,  cmap='turbo', marker="^", s=s, label="Nadir SWH [m]", transform=ccrs.PlateCarree()) 
    #ax.scatter(lon_nadir[2220:], lat_nadir[2220:], color="cyan", vmin=vmin, vmax=vmax,  cmap='turbo', marker="^", s=60, label="Nadir SWH [m]", transform=ccrs.PlateCarree()) 
    plt.legend(loc="upper right")
    return fig, ax



def plot_L2_swot_variable(ds_swot, var = "swh_karin", area = [-180, 180, -90, 90], vmin=0, vmax=8, title="Insert_title", Lx=12, title_fontsize = 24, fontsize=16, shrink=0.7, x_swot = 0.435, y_swot = 0.89, x_title=0.5, y_title=1.03, aspect = 15, pad = 0.05, cmap = "jet", already_flipped=False, show_nadir_altimeter=True):

    lon_map_min, lon_map_max, lat_map_min, lat_map_max = [area[i] for i in range(4)]
    
    ds_swot, t_ini_swot_formatted, t_end_swot_formatted = quick_format_ds_swot(ds_swot, area, already_flipped=already_flipped)

    #Lx, Ly = geoscale_fig(lon_map_min, lon_map_max, lat_map_min, lat_map_max, Lx=Lx)
    plt.rcParams.update({'font.size': fontsize})  
    #fig = plt.figure(figsize=(Lx, Ly))
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), subplot_kw={"projection": ccrs.Mercator()}, constrained_layout=True)

    #proj = ccrs.LambertConformal(central_longitude=(lon_map_min+lon_map_max)/2, central_latitude=(lat_map_min+lat_map_max)/2)
    #fig, ax = plt.subplots(subplot_kw={'projection': proj})

    
    ax.set_extent([lon_map_min, lon_map_max, lat_map_min, lat_map_max], crs=ccrs.PlateCarree())

    
    ds_swot[var].plot(ax=ax, x="longitude", y="latitude", cmap=cmap, vmin=vmin, vmax=vmax,  transform=ccrs.PlateCarree(), cbar_kwargs={ "shrink": shrink,       # Réduit la hauteur de la colorbar (0-1)
                                                                                                                                          "aspect": aspect,        # Ajuste le ratio largeur/hauteur
                                                                                                                                          "pad": pad,              # Espace entre la colorbar et le plot
                                                                                                                                          "extend": "neither",
                                                                                                                                          "label": "SWH [m]"})         
    _add_features(ax)
    ax.set_xlabel("Longitude [°]")
    ax.set_ylabel("Latitude [°]")
    ax.set_title(title, fontsize=title_fontsize,  weight='bold', family=font_regular.get_name(), x=x_title, y=y_title) # fontproperties=font_bold)
    ax.grid()
    fig.text(x=x_swot, y=y_swot, s="SWOT Timespan: {} --- {} \n ".format(
    t_ini_swot_formatted,
    t_end_swot_formatted[-8:]),
    ha='center')
    cycle, n_pass = find_cycle_and_pass_from_L2_LR_SSH(ds_swot=ds_swot)
    fig.text(x=x_swot, y=y_swot, s=f"\n \n \n ### Cycle: {cycle} ===  Pass: {n_pass} ###", ha='center')
    return fig, ax


##########################
# DISPLAY CYCLE AND PASS #
# #########################


def find_cycle_and_pass_from_Poseidon_3C(ds_swot_poseidon=None, poseidon_path=None):
    if not ds_swot_poseidon:
        ds_swot_poseidon = xr.open_dataset(poseidon_path)
    
    cycle = str(ds_swot_poseidon.attrs["cycle"])
        
    if len(cycle)==1:
        cycle = "00" + cycle
    elif len(n_pass)==2:
        cycle = "0" + cycle
        
    n_pass = str(ds_swot_poseidon.attrs["relative_pass_number"])
    
    if len(n_pass)==1:
        n_pass = "00" + n_pass
    elif len(n_pass)==2:
        n_pass = "0" + n_pass

    return cycle, n_pass


def find_cycle_and_pass_from_L2_LR_SSH(ds_swot=None, swot_path=None):
    if not ds_swot:
        ds_swot = xr.open_dataset(swot_path)
    
    cycle = str(ds_swot.attrs["cycle_number"])
    
    if len(cycle)==1:
        cycle = "00" + cycle
    elif len(cycle)==2:
        cycle = "0" + cycle
        
    n_pass = str(ds_swot.attrs["pass_number"])
    
    if len(n_pass)==1:
        n_pass = "00" + n_pass
    elif len(n_pass)==2:
        n_pass = "0" + n_pass

    return cycle, n_pass


def add_swot_path_to_ines_cases_locations(df_locations):
    selected_swot_paths_list = []
    
    for i in range(len(df_locations)):
        
        cycle, n_pass = str(df_locations["swot_cycle"].iloc[i]), str(df_locations["swot_pass"].iloc[i])
        
        if len(cycle)==1:
            cycle = "00" + cycle
        elif len(cycle)==2:
            cycle = "0" + cycle
            
        if len(n_pass)==1:
            n_pass = "00" + n_pass
        elif len(n_pass)==2:
            n_pass = "0" + n_pass
            
        karin_filename_i = glob.glob(f"/home/datawork-cersat-public/project/mpc-sentinel1/data/ancillary/SWOT_L2_KARIN_LR_WindWave_AVISO/*/*{cycle}_{n_pass}*.nc")[0]
        selected_swot_paths_list.append(karin_filename_i)
    
    df_locations["swot_path"] = selected_swot_paths_list
    df_locations.to_csv(r"/home1/datahome/msimonne/CDD/Projects/Rain/data/ines_swot_cases.csv")


def geoscale_fig(lon_map_min, lon_map_max, lat_map_min, lat_map_max, Lx=12):
    # Geographic scaling
    Rt = 6371  # km
    mean_lat_rad = np.radians((lat_map_min + lat_map_max)/2)
    dx = Rt * np.cos(mean_lat_rad) * np.radians(lon_map_max - lon_map_min)
    dy = Rt * np.radians(lat_map_max - lat_map_min)
    scale_fact = dy / dx
    print(f"dx (km): {dx:.2f}, dy (km): {dy:.2f}, scale: {scale_fact:.2f}")
    # Full figure size
    #Lx = 12  # inches
    Ly = Lx * scale_fact
    return Lx, Ly

import numpy as np

def _label_with_scipy(mask, connectivity):
    from scipy import ndimage as ndi
    structure = ndi.generate_binary_structure(mask.ndim, connectivity)
    labels, n = ndi.label(mask, structure=structure)
    return labels, n

def remove_islands(arr, min_size=10, connectivity=1, copy=True):
    """
    Remove connected components of non-NaN values smaller than min_size.

    Parameters
    ----------
    arr : ndarray
        Input array with numeric entries and np.nan representing missing data.
    min_size : int
        Components with fewer than min_size pixels will be removed (set to np.nan).
    connectivity : int 
        Neighborhood connectivity: 1 for face-adjacent, arr.ndim for full adjacency.
    copy : bool
        If True, operate on a copy and return it; otherwise modify in-place.
    """
    if not isinstance(arr, np.ndarray):
        arr = np.array(arr)
    if copy:
        out = arr.copy()
    else:
        out = arr

    mask = ~np.isnan(out)  # True where data exists (foreground)
    if not np.any(mask):
        return out  # nothing to do

    island_labels, n_island_labels = _label_with_scipy(mask, connectivity=connectivity)
    if n_island_labels == 0:
        return out

    # compute sizes
    # island_labels are 1..n_island_labels
    counts = np.bincount(island_labels.ravel())
    # counts[0] is background count where label==0 (NaN region)
    # For each label i, counts[i] is component size
    # Identify small_island components
    small_island = np.where(counts < min_size)[0]
    # ignore label 0
    small_island = small_island[small_island != 0]

    show_verbose = False
    if show_verbose:
        print("\n")
        print("counts", counts)
        print("np.where(counts < min_size)[0]", np.where(counts < min_size)[0])
        #print("np.argwhere(counts < min_size)[0]", np.argwhere(counts < min_size)[0])
        print("unique_island_labels", np.unique(island_labels))
        print("island_labels", island_labels)
        print("small_island", small_island)
        print("\n")
    
    if small_island.size == 0:
        return out
    
    # set pixels of small_island components to NaN
    mask_small_island = np.isin(island_labels, small_island)
    if show_verbose:
        print("mask_small_island", mask_small_island)
    out[mask_small_island] = np.nan
    return out

"""

# Demo 1: 1D
a1 = np.array([np.nan, 1, 2, np.nan, 3, np.nan, 4, 5, 6, np.nan])
print("Original 1D:", a1)
res1 = remove_islands(a1, min_size=2)  # remove components smallder than 2
print("Removed islands (min_size=2):", res1)

# Demo 2: 2D example
a2 = np.array([
    [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    [np.nan,  1.0,   2.0,   np.nan, 4.0,   np.nan],
    [np.nan,  3.0,   np.nan, np.nan, 5.0,   np.nan],
    [np.nan,  np.nan, np.nan, np.nan, np.nan, np.nan],
    [np.nan,  7.0,   8.0,   9.0,   np.nan, np.nan]
])
print("\nOriginal 2D:\n", a2)
res2 = remove_islands(a2, min_size=3, connectivity=1)
print("\nAfter removing islands < 3 (face connectivity):\n", res2)

# Demo 3: 2D with full connectivity where diagonal joins count
a3 = np.array([
    [np.nan, np.nan, np.nan, np.nan],
    [np.nan, 1.0,    np.nan, np.nan],
    [np.nan, np.nan, 2.0,    np.nan],
    [np.nan, np.nan, np.nan, np.nan]
])
print("\nOriginal diag-joined 2D:\n", a3)
res3_face = remove_islands(a3, min_size=2, connectivity=1)
print("\nRemoved with face-connectivity (min_size=2):\n", res3_face)

res3_full = remove_islands(a3, min_size=2, connectivity=2)  # full connectivity in 2D

print("\nRemoved with full-connectivity (min_size=2):\n", res3_full)

# Return variables for user inspection in the notebook
#a1, res1, a2, res2, a3, res3_face, res3_full

"""





def Qkk(Hs_array):
    if Hs_array.shape[0] != Hs_array.shape[1]:
        return "Error: chosen area is not squared."
    else:
        L = 2000 * Hs_array.shape[0] # 2000 pour avoir en m, car dx = dy = 2 km sur KaRIn @ 2 km resolution
        return (L * np.std(Hs_array)) / (np.pi * np.sqrt(2) * np.mean(Hs_array))
    


def _():
    ds_swot, t_ini_swot_formatted, t_end_swot_formatted = quick_format_ds_swot(ds_swot, area = [-180, 180, -90, 90])
    


# We'll provide a function that removes "data islands" (connected regions of non-NaN values)
# that are smaller than a threshold size. It supports N-D arrays.
# It will try to use scipy.ndimage.label for speed, and fall back to a pure-numpy
# BFS-labeler if scipy is not available.
#
# The function signature:
#   remove_islands(arr, min_size=10, connectivity=1, copy=True)
# - arr: numpy array (any shape), contains numeric data and np.nan for missing
# - min_size: components with < min_size non-nan pixels will be set to np.nan
# - connectivity: for N-D arrays, connectivity=1 means face-adjacency (4-connectivity in 2D,
#                 6 in 3D), connectivity=ndim means full adjacency (8 in 2D, 26 in 3D).
# - copy: whether to operate on a copy
#
# We'll run quick demos for 1D and 2D arrays.



def plot_swot_footprint(ds_swot, ax, c="red", lw=3):
    index_swot_swath_edges = [0, 29, 39, -1]
    #ax.grid()
    for idx in index_swot_swath_edges:
        ax.plot(ds_swot.longitude.values[:,idx], ds_swot.latitude.values[:,idx], color=c, linewidth=lw)
    ax.plot(ds_swot.longitude.values[0,:29], ds_swot.latitude.values[0,:29], color=c, linewidth=lw)
    ax.plot(ds_swot.longitude.values[-1,:29], ds_swot.latitude.values[-1,:29], color=c, linewidth=lw)
    ax.plot(ds_swot.longitude.values[0,39:], ds_swot.latitude.values[0,39:], color=c, linewidth=lw)
    ax.plot(ds_swot.longitude.values[-1,39:], ds_swot.latitude.values[-1,39:], color=c, linewidth=lw, label="SWOT footprint")


def num_to_qual_flags(num):
    flags = []
    for k in range(32):
        bit = int(num // 2**(31-k))
        num_bit += str(bit)
        if bit == 1:
            flags.append(2**(31-k))
            print(2**(31-k))
            num = num  -  2**(31-k) 
    return flags
    

def filter_df_with_shapely_box(df, area):
    from shapely.geometry import box
    from shapely.wkt import loads  # In case your polygons are stored as WKT strings
    
    df["s1_geom"] = df["s1_geom"].apply(lambda geom: loads(geom) if isinstance(geom, str) else geom)
    lon_min, lon_max, lat_min, lat_max = area
    df_filt = df[df["s1_geom"].apply(lambda poly: poly.intersects(box(lon_min, lon_max, lat_min, lat_max)))] # Filter the rows where polygon intersects (or is contained in) the bounding box
    
    return df_filt

# Fonction permettant d'afficher les géométries d'un shapefile 
def show_shp(ax, sf, color='white', edgecolor='black', zorder=5):
    for shape in sf.shapeRecords(): 
        x = [i[0] for i in shape.shape.points[:]]
        y = [i[1] for i in shape.shape.points[:]]
        ax.fill(x,y, color=color, lw=1, edgecolor=edgecolor, zorder=zorder)

    # For each shape in the shapefile:
    #   1] Extracts the x and y coordinates of its points.
    #   2] Draws a filled polygon (ax.fill) on the map.


# Méthode pour masquer géographiquement une partie d'un dataset
def mask_ds_by_area(ds, area):
    # Create spatial mask
    mask_lon = (ds.longitude >= area[0]) & (ds.longitude <= area[1])
    mask_lat = (ds.latitude >= area[2]) & (ds.latitude <= area[3])
    mask = mask_lon & mask_lat

    print("Mask shape:", mask.shape)
    print("Mask has any True:", mask.any().item())

    # Identify spatial variables only (with dims num_lines, num_pixels)
    spatial_dims = ('num_lines', 'num_pixels')
    spatial_vars = [var for var in ds.data_vars if ds[var].dims == spatial_dims]

    # Create a new dataset with only those spatial vars + coords
    ds_spatial = ds[spatial_vars]
    ds_spatial['latitude'] = ds['latitude']
    ds_spatial['longitude'] = ds['longitude']


    # Apply mask
    return ds_spatial.where(mask, drop=True)

# mask_good_qual = ds_225_norway_c.swh_karin_qual < 100

# Méthode pour masquer géographiquement une partie d'un dataset
def mask_swh_karin_qual_dataset(ds, threshold=5):
    # Create  mask
    mask = ds.swh_karin_qual < threshold
    
    print("Mask shape:", mask.shape)
    print("Mask has any True:", mask.any().item())

    # Identify spatial variables only (with dims num_lines, num_pixels)
    spatial_dims = ('num_lines', 'num_pixels')
    spatial_vars = [var for var in ds.data_vars if ds[var].dims == spatial_dims]

    # Create a new dataset with only those spatial vars + coords
    ds_spatial = ds[spatial_vars]
    ds_spatial['latitude'] = ds['latitude']
    ds_spatial['longitude'] = ds['longitude']


    # Apply mask
    return ds_spatial.where(mask)#, drop=True)

# ds_225_norway_c_good_qual = masq_swh_karin_qual_dataset(ds_225_norway_c)
