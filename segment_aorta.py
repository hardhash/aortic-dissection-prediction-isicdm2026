"""Run standard TotalSegmentator in its own Python process."""

if __name__ == "__main__":
    import os
    from totalsegmentator.config import setup_totalseg, set_config_key, setup_nnunet

    setup_totalseg()
    set_config_key("send_usage_stats", False)
    if os.environ.get("METHOD1_SEG_IO") == "sequential":
        # Use the single-case path on Windows hosts with unavailable named pipes.
        setup_nnunet()
        from totalsegmentator.nnunet import nnUNetPredictor

        def one_case(
            self,
            src,
            dst,
            *,
            save_probabilities,
            overwrite,
            num_processes_preprocessing,
            num_processes_segmentation_export,
            folder_with_segs_from_prev_stage,
            num_parts,
            part_id,
            use_cropped_logits_resampling=False
        ):
            if (num_parts, part_id) != (1, 0):
                raise ValueError("Sequential mode supports only a single job.")
            return self.predict_from_files_sequential(
                src,
                dst,
                save_probabilities,
                overwrite,
                folder_with_segs_from_prev_stage,
                use_cropped_logits_resampling=use_cropped_logits_resampling,
            )

        nnUNetPredictor.predict_from_files = one_case
    from totalsegmentator.bin.TotalSegmentator import main

    main()
