# mapp-tricks package
Reusable code developed during my PhD in the Medical Applications of Particle Physics (MAPP) group at the University of Bern. It has several modules, *some* of which are explained below. The other modules I figured are too specific and probably not useful for others. Also I do not perform extensive testing and validation of the code, so please use at your own risk. I sometimes change modules and functions without notice.

Please note that the documentation is by no means complete - you will find much undocumented functions, variables and classes in the code. If you have questions feel free to contact me. I only documented the parts that were used by colleagues or students.

To parse .CNF spectra files I used the python script from this [repository](https://github.com/pbellino/CNFreader).

Use at your own risk!
- Lars Eggimann

## Usage of HPGeCalibration
The `HPGeCalibration` module provides a convenient tool to evaluate the efficiency of our two HPGe detectors (Nicknamed Akimov and Toptunov). It has some useful formulas to calculate the activity of a peak at the end of the beam or at the start of measurement.

At moment there these calibration keys:
```
calibration_2018: Full calibration for Akimov only, including level 0-10 with and without aluminum foil, created in 2018
calibration_2025: Partial calibration data for Akimov, only level 1 ,2, 9 and 10 were measured with alu foil, created end of 2025,
```

Basic usage for directly getting the activity at the end of the beam:
```python
from mapp_tricks.spectrometer_calibrations import HPGeCalibration

calibration = HPGeCalibration(
    detector_name='Akimov',
    calibration_name='calibration_2018',
    level=1,
    with_aluminum_foil=True
)

A_EoB = calibration.get_activity_for_peak_at_end_of_beam(
    peak_area=...,
    peak_energy=...,
    life_time=...,
    real_time=...,
    cooling_time=...,
    branching_ratio=...,
    half_life=...,
)

print(f"Activity at end of beam: {A_EoB:.3f} Bq")
```

Or just the efficiency:
```python
efficiency = calibration.evaluate_efficiency_at_energy(
    energy=...
)

print(f"Efficiency: {efficiency:.3f}")
```

You can also ask for activity of peak at the start of spectra measurement:
```python
A_SoM = calibration.get_activity_for_peak_at_start_of_measurement(
    peak_area=...,
    peak_energy=...,
    life_time=...,
    real_time=...,
    branching_ratio=...,
    half_life=...,
)

print(f"Activity at start of measurement: {A_SoM:.3f} Bq")
```

You can also show the fit to visually verify the calibration:
```python
calibration.get_plot().show()
```

## Usage of X-ray Spectrometer Efficiency Calibration
The math and general implementation was developed by Samuel Dominique Juillerat (TODO: add link to rhodium paper once published or his masters thesis). I wrapped it in a class to make the functionality easily accessible in a package.

Basic usage is similar to the `HPGeCalibration` module.

```python
from mapp_tricks.spectrometer_calibrations import XRayCalibration

calib = XRayCalibration(level=10, source_radius=0)
eff = calib.evaluate_efficiency_at(energy_in_keV=40) # energy_in_keV can also be a ufloat
```
Note that for a `source_radius > 0` the efficiency calculation accounts for the geometry of a disk source with given radius. This computation takes very long (several seconds) since it performs integration over the source surface and detector surface. For point like sources (source_radius=0) the computation is almost instant and is default value.

**Important:** For measurements on lower the levels the influence of the `source_radius` becomes more important since the detector is closer to the source. There the trade-off between computation time and accuracy has to be considered.


To get the plot of the efficiency calibration fit:
```python
fig = calib.get_plot()
```

Which will return the matplotlib figure object (Samuel implemented this module with matplotlib). 

Note that this plot will be for a point like source and does not account for extended source geometries even if the calibration was initialized with a non-zero source radius.


## Usage Orbitos Utils
ORBITOS is a custom software developed to control and acquire data from various beam shaping and monitoring devices.

### ElectrometerDataAnalyzer
The `orbitos_utils` module provides a convenient tool to plot and analyze data from the electrometer in its most simple use case. For more advanced analysis one can still use the util to easily extract the raw data and perform custom analysis.

```python
from mapp_tricks.orbitos_utils import ElectrometerDataAnalyzer

eda = ElectrometerDataAnalyzer(path_to_csv="data/electrometer_data.csv")
electrometer_data = eda.analyze_beam_data()
```

The `electrometer_data` is a python object that contains the following attributes:
```python
class BeamData:
    start_of_beam: datetime
    end_of_beam: datetime
    t_irradiation: float
    integrated_charge: ufloat
    plot: go.Figure
```

i.e. to get the integrated charge (which is a ufloat):
```python
integrated_charge = electrometer_data.integrated_charge
print(f"Integrated charge: {integrated_charge:.3f} C")
```

To get only the raw data:
```python
eda = ElectrometerDataAnalyzer(path_to_csv="data/electrometer_data.csv")

raw_data = eda.df
```
The raw data is a pandas dataframe which looks like this
```
      timestamp       current                   datetime
0  1.756286e+09  1.500000e-12 2025-08-27 11:05:49.924095
1  1.756286e+09 -1.000000e-12 2025-08-27 11:05:50.227460
2  1.756286e+09 -5.000000e-13 2025-08-27 11:05:50.530236
3  1.756286e+09 -8.000000e-13 2025-08-27 11:05:50.834038
4  1.756286e+09 -5.000000e-13 2025-08-27 11:05:51.140312
...
```

#### Integrated Correction Factor
It also calculates the integrated correction factor accounting for the decay of a isotope produced during irradiation. It accounts for irregular beam-shape and accurately integrates the needed correction factor to effectively determine i.e. the cross section of a reaction. It is implemented according to the following equation:
$$
f(t) = \frac{\int_0^t P(t')\,dt'}{e^{-\lambda t}\int_0^t e^{\lambda t'} P(t')\,dt'}
$$
, where $P(t)$ is the production rate (which is proportional to the beam current for all times $t'$) and $\lambda$ is the decay constant of the isotope. For constant $P(t) = P$ this yields:
$$
f(t) = \frac{\lambda t}{1 - e^{-\lambda t}}
$$
, which is the well known correction factor we use for i.e. the cross section calculation.

To get the integrated correction factor one can use the following example for a Tc101 peak:

```python
eda = ElectrometerDataAnalyzer(path_to_csv="data/messy_beam_electrometer_data.csv")

electrometer_data = eda.analyze_beam_data()
integrated_correction_factor = eda.get_integrated_correction_factor(
    half_life=14.12 * 60
)

print(f"Integrated correction factor: {integrated_correction_factor:.3f}")
```

## Usage of Stopping Power
Calculates the energy of a proton after passing through a foil, using the bundled SRIM stopping power data (up to 20 MeV).

```python
from uncertainties import ufloat
from mapp_tricks.stopping_power import available_materials, get_exit_energy

print(available_materials())  # ['Al', 'Ti', 'Cu', 'Nb', 'Mo']

E_out = get_exit_energy('Cu', incident_energy_MeV=ufloat(18, 0.1), thickness_um=ufloat(25, 0.5))
print(f"Exit energy: {E_out:.3f} MeV")
```
By default a 5% stopping power uncertainty is assumed, change it with `stopping_power_factor=ufloat(1.0, 0.02)`. For a foil stack, use the exit energy as the incident energy of the next foil. The stopping power error is then shared by all foils; when you change it, create the `ufloat` once and pass the same object for every foil. The density is taken from the SRIM file unless `density_g_cm3` is given. To add a material, put its SRIM table in `mapp_tricks/stopping_power/data`, named like `MSP_29Cu_srim.txt`.

## Usage of Film Analyzer
The `film_analyzer` module provides tools to analyze scanned images of gafchromic films. It can read the image, extract the RGB channels, and convert the pixel values to dose using a calibration curve defined in a bundled JSON file.
### Basic Usage
```python
from mapp_tricks.film_analyzer.film_analyzer import  FilmAnalyzer

fa = FilmAnalyzer(
    folder='./data/film_reader_test_data/',
    dpi=1200,
    calibration_key='EBT3_new_METAS_ImageJwRGB',
    plot_downsample=0.5
)
```
In order to analyze films we need information about the center positiona and ROI shape and size. This is done via a config file that can be generated as a template and then has to be edited manually, using the film analyzer is a iterative process.
To generate a template config file and save it:
```python
config = fa.generate_default_config(
    default_shape='circular',
    default_max_dose=10.0,
)
fa.save_config(config, fa.folder / 'config.json')
```

Be careful on to not rerun the config generation and saving part after editing the config file manually, otherwise your changes will be overwritten!

Comment out or otherwise avoid re-running the config generation part and add the snippet below to run the analysis:
```python
config = fa.load_config(fa.folder / 'config.json')
fa.process_all(config)
```
This will create a subfolder `results/` in the folder where the images are located. In this folder you will find dose maps and profiles for each film analyzed and also a summary file `summary.csv` that contains the mean dose and standard deviation and other information in the ROI for each film.

If you only need to analyze a single film you will need to put it in its own folder (this is just how it is implemented currently) and do the same steps as above.

Now use the generated html plots to optimize the config file and re-run the analysis until satisfied. Make sure to not overwrite the config file with the generated one each time you run the analysis -> remove the saving and generating part after the first time.

