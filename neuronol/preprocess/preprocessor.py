from enum import Enum
from pathlib import Path

import mne


class CleaningMethod(str, Enum):
    ICA = "ica"
    SSP = "ssp"


class CleaningMode(str, Enum):
    OCULAR = "ocular"
    CARDIAC = "cardiac"


class Preprocessor:
    raw: mne.io.Raw
    report: mne.Report
    figs = []
    titles = []

    def __init__(
        self,
        fpath_raw: Path | str,
        fpath_report: Path | str | None = None,
        clean_cardiac: str | None = None,
        clean_ocular: str | None = None,
    ) -> None:
        self.fpath_raw = Path(fpath_raw)
        if fpath_report is not None:
            self.fpath_report = Path(fpath_report)
            self.save_mne_report = True
        else:
            self.fpath_report = None
            self.save_mne_report = False
        self.clean_cardiac = (
            CleaningMethod(clean_cardiac) if clean_cardiac is not None else None
        )
        self.clean_ocular = (
            CleaningMethod(clean_ocular) if clean_ocular is not None else None
        )
        # Instantiate MNE report (if needed)
        if self.save_mne_report:
            self.report = mne.Report(title="Ocular and/or cardiac artifact correction")

    def read_raw_data(self):
        """
        Read raw data (.fif file) as MNE raw object.
        """
        # Read data
        self.raw = mne.io.read_raw_fif(self.fpath_raw)  # , eog="auto", ecg=["EKG"]
        # Add raw to MNE report
        if self.save_mne_report:
            self.report.add_raw(raw=self.raw, title="Raw", psd=False)
        # Load data into memory
        self.raw.load_data()

    def find_artifact_ic(self, mode: str, l_freq=1, h_freq=40, n_components=30):
        """
        Fit Independent Component Analysis (ICA) to raw and find artifact ICs to exclude.
        """
        # if self.raw is not None:

        # (Frequency) filter data to remove slow drifts - since filtering is a linear
        # operator, the ICA solution found from the filtered data can be applied to
        # the unfiltered data.
        filt_raw = self.raw.copy().filter(l_freq=l_freq, h_freq=h_freq)

        # Fitting the ICA solution
        ica = mne.preprocessing.ICA(
            n_components=n_components, max_iter="auto", random_state=42
        )
        ica.fit(filt_raw)

        # Plotting the ICA solution
        fig = ica.plot_sources(filt_raw, show_scrollbars=False)
        if self.save_mne_report:
            self.report.add_figure(
                fig=fig,
                title="ICA sources: time series",
                section="Independent Component Analysis (ICA)",
                image_format="PNG",
            )

        # Visualize the scalp field distribution of ICA components
        fig = ica.plot_components()
        if self.save_mne_report:
            self.report.add_figure(
                fig=fig,
                title="ICA sources: scalp field distributions",
                section="Independent Component Analysis (ICA)",
                image_format="PNG",
            )

        # artifact_ic_indices = []

        # Start with empty list of excluded ICs
        ica.exclude = []

        if mode == "ocular":
            # Get evoked ocular activity
            # eog_evoked = mne.preprocessing.create_eog_epochs(self.raw).average()
            evoked_ocular = create_ocular_epochs_from_events(filt_raw).average()
            self.figs.append(evoked_ocular.plot_joint())
            self.titles.append("Evoked EOG")

            # Find which ICs match the EOG pattern
            # eog_indices_ica, eog_scores_ica = ica.find_bads_eog(raw)
            ocular_ic_indices = [0]
            # ica.exclude = ocular_ic_indices

            # Show effect of removing selected blink IC(s) on time series data
            fig = ica.plot_overlay(filt_raw, exclude=ocular_ic_indices)
            if self.save_mne_report:
                self.report.add_figure(
                    fig=fig,
                    title="Effect of removing selected blink IC(s)",
                    section="Independent Component Analysis (ICA)",
                    image_format="PNG",
                )

            # Exclude selected blink ICA components from data
            ica.exclude = ocular_ic_indices

            # Plot ICs applied to the averaged blink epochs, with
            # excluded ICs highlighted
            fig = ica.plot_sources(evoked_ocular)
            if self.save_mne_report:
                self.report.add_figure(
                    fig=fig,
                    title="ICs applied to the averaged blink epochs",
                    section="Independent Component Analysis (ICA)",
                    image_format="PNG",
                )

    #     # Add ICA to Report
    #     if make_report:
    #         report.add_ica(
    #             ica=ica,
    #             title="ICA cleaning of ocular artifacts",
    #             inst=raw,
    #             eog_evoked=eog_evoked_ica,
    #             eog_scores=eog_scores_ica,
    #             n_jobs=4,  # could be increased
    #         )
    #
    #     # Plot ICs applied to raw data with EOG matches highlighted
    #     if ica.n_components > 15:
    #         ica_inds = np.arange(ica.n_components)
    #         figs.append(
    #             ica.plot_sources(raw, show_scrollbars=False, picks=ica_inds[:15])
    #         )
    #         titles.append(
    #             "EOG: Plot ICs applied to raw data with EOG matches highlighted - Part 1"
    #         )
    #         figs.append(
    #             ica.plot_sources(raw, show_scrollbars=False, picks=ica_inds[15:])
    #         )
    #         titles.append(
    #             "EOG: Plot ICs applied to raw data with EOG matches highlighted - Part 2"
    #         )
    #     else:
    #         figs.append(ica.plot_sources(raw, show_scrollbars=False))
    #         titles.append(
    #             "EOG: Plot ICs applied to raw data with EOG matches highlighted"
    #         )
    #
    # if clean_cardiac_ica:
    #     # Start with empty list of excluded ICs
    #     ica.exclude = []
    #
    #     # Get evoked cardiac activity
    #     ecg_evoked_ica = mne.preprocessing.create_ecg_epochs(raw).average()
    #     ecg_evoked_ica.apply_baseline(baseline=(None, -0.2))
    #     figs.append(ecg_evoked_ica.plot_joint())
    #     titles.append("Evoked ECG")
    #
    #     # Find which ICs match the ECG pattern and select only the first ICA component
    #     ecg_indices_ica_all, ecg_scores_ica_all = ica.find_bads_ecg(raw)
    #     ecg_indices_ica = [ecg_indices_ica_all[0]]
    #     ecg_scores_ica = np.zeros((ica.n_components,))
    #     ecg_scores_ica[ecg_indices_ica] = ecg_scores_ica_all[ecg_indices_ica]
    #     ica.exclude = ecg_indices_ica
    #
    #     # Add ICA to Report
    #     if make_report:
    #         report.add_ica(
    #             ica=ica,
    #             title="ICA cleaning of cardiac artifacts",
    #             inst=raw,
    #             ecg_evoked=ecg_evoked_ica,
    #             ecg_scores=ecg_scores_ica,
    #             n_jobs=4,  # could be increased
    #         )
    #
    #     # Plot ICs applied to raw data with ECG matches highlighted
    #     if ica.n_components > 15:
    #         ica_inds = np.arange(ica.n_components)
    #         figs.append(
    #             ica.plot_sources(raw, show_scrollbars=False, picks=ica_inds[:15])
    #         )
    #         titles.append(
    #             "ECG: Plot ICs applied to raw data with ECG matches highlighted - Part 1"
    #         )
    #         figs.append(
    #             ica.plot_sources(raw, show_scrollbars=False, picks=ica_inds[15:])
    #         )
    #         titles.append(
    #             "ECG: Plot ICs applied to raw data with ECG matches highlighted - Part 2"
    #         )
    #     else:
    #         figs.append(ica.plot_sources(raw, show_scrollbars=False))
    #         titles.append(
    #             "ECG: Plot ICs applied to raw data with ECG matches highlighted"
    #         )
    #
    # reconst_raw = raw.copy()
    # if clean_cardiac_ica or clean_ocular_ica:
    #     # Combine ICs with ocular and cardiac artifacts
    #     ica.exclude = eog_indices_ica + ecg_indices_ica
    #
    #     # Reconstruction of raw data after ICA exclusion
    #     ica.apply(reconst_raw)
    #
    # ## Use SSP to remove cardiac artifacts
    #
    # if clean_cardiac_ssp:
    #     # Visualizing the artifacts
    #     ecg_epochs_ssp = mne.preprocessing.create_ecg_epochs(raw)
    #     ecg_evoked_ssp = ecg_epochs_ssp.average()
    #     ecg_evoked_ssp.apply_baseline((None, None))
    #     figs.append(ecg_evoked_ssp.plot_joint())
    #     titles.append("Evoked ECG")
    #
    #     # Calculate ECG-removal projection matrix
    #     ecg_projs_ssp, _ = mne.preprocessing.compute_proj_ecg(raw, n_eeg=2, reject=None)
    #
    #     # Visualize the topographies and effects of removed ECG projections
    #     figs.append(
    #         mne.viz.plot_projs_joint(ecg_projs_ssp, ecg_evoked_ssp, picks_trace=None)
    #     )
    #     titles.append("Removed projectors of cardiac activity")
    #
    #     # Add SSP projections to the raw data and activate them
    #     reconst_raw.add_proj(ecg_projs_ssp)
    #     reconst_raw.apply_proj()
    #
    # ## Visualize repair, save reconstructed data, and generate diagnostic report
    #
    # # Visualize repair
    # n_blocks = int(np.ceil(raw.times[-1] / 10))
    # figs_raw = []
    # caps_raw = []
    # figs_reconst_raw = []
    # caps_reconst_raw = []
    # for i_blk in range(n_blocks):
    #     start_time = 0 + i_blk * 10
    #     figs_raw.append(
    #         raw.plot(
    #             n_channels=len(raw),
    #             show_scrollbars=False,
    #             start=start_time,
    #             duration=10,
    #         )
    #     )
    #     caps_raw.append("Original raw: Slide-%02d" % (i_blk + 1))
    #     figs_reconst_raw.append(
    #         reconst_raw.plot(
    #             n_channels=len(raw),
    #             show_scrollbars=False,
    #             start=start_time,
    #             duration=10,
    #         )
    #     )
    #     caps_reconst_raw.append("Reconstructed raw: Slide-%02d" % (i_blk + 1))
    #
    # # Export preprocessed data to a new .fif file
    # reconst_raw.save(fpath_reconst_raw, overwrite=True)
    #
    # # Save final report
    # if make_report:
    #     for fig, title in zip(figs, titles):
    #         report.add_figure(fig=fig, title=title)
    #     report.add_figure(fig=figs_raw, title="Original raw", caption=caps_raw)
    #     report.add_figure(
    #         fig=figs_reconst_raw, title="Reconstructed raw", caption=caps_reconst_raw
    #     )
    #     report.save(fpath_report, overwrite=True, open_browser=False)
    #     plt.close("all")
    #
    # return reconst_raw


def create_ocular_epochs_from_events(
    raw: mne.io.Raw,
    event_name: str = "Blink",
    tmin=-1,
    tmax=0.5,
    baseline=(None, -0.8),
):
    """
    Create MNE Epochs object from embedded blink events.
    """
    epochs = mne.Epochs(raw, tmin=tmin, tmax=tmax, baseline=baseline, preload=True)
    return epochs[event_name]
