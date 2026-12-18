"""Regenerates only the three selected modular Fama figures."""
from series_generators import generate_fama_series
from plot_acfs import make_acfs_plot
from plot_integration_impulse import make_integration_impulse_plot
from plot_acf_pacf_memory import make_acf_pacf_memory_plot

def main():
    series = generate_fama_series()
    make_acfs_plot(series)
    make_integration_impulse_plot(series)
    make_acf_pacf_memory_plot()

if __name__ == "__main__":
    main()
