# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import logging
from typing import Dict, Union, List

from classifier.da_classifier_builder import (
    LDAClassifierBuilder, 
    RegularQDAClassifierBuilder, 
    LowRankQDAClassifierBuilder
)

from classifier.sgd_classifier_builder import SGDClassifierBuilder
from classifier.gaussian_classifier import GaussianStatistics

class ClassifierReconstructor:
    """
    Unified Classifier Reconstruction Module.
    
    Supported types: "lda", "qda", "low_rank_qda", "sgd"
    """
    def __init__(self, device="cuda", **kwargs):
        self.device = device
        self.kwargs = kwargs

        # --- LDA Configuration ---
        if 'lda_reg_alpha' in kwargs:
            self.lda_reg_alpha = kwargs['lda_reg_alpha']
            logging.info(f"[ClassifierReconstructor] LDA regularization alpha set to {self.lda_reg_alpha}")
        else:
            self.lda_reg_alpha = 0.1

        # --- QDA Configuration ---
        if all(k in kwargs for k in ('qda_reg_alpha1', 'qda_reg_alpha2', 'qda_reg_alpha3')):
            self.qda_reg_alpha1 = kwargs['qda_reg_alpha1']
            self.qda_reg_alpha2 = kwargs['qda_reg_alpha2']
            self.qda_reg_alpha3 = kwargs['qda_reg_alpha3']
            logging.info(
                "[ClassifierReconstructor] QDA regularization alphas set to %s, %s, %s",
                self.qda_reg_alpha1, self.qda_reg_alpha2, self.qda_reg_alpha3,
            )
        else:
            self.qda_reg_alpha1 = 0.20
            self.qda_reg_alpha2 = 2.00
            self.qda_reg_alpha3 = 0.40

        # --- Low Rank Configuration ---
        # Capture rank from kwargs, default to 64 if not provided
        self.rank = kwargs.get('rank', 64)
        if 'rank' in kwargs:
             logging.info(f"[ClassifierReconstructor] LowRank QDA rank set to {self.rank}")

    def build_classifiers(self, stats: Dict[int, GaussianStatistics], classifier_type: Union[str, List[str]] = ["lda", "low_rank_qda"]) -> Dict[str, nn.Module]:
        if isinstance(classifier_type, str):
            classifier_types = [classifier_type]
        else:
            classifier_types = classifier_type
        
        out = {}
        for cls_type in classifier_types:
            classifier_builder = self._get_classifier_builder(cls_type)
            
            if classifier_builder is not None:
                # Build classifier using the stats object
                out[cls_type] = classifier_builder.build(stats)
                logging.info(f"[Classifier] Built {cls_type.upper()} classifier.")
            else:
                 logging.warning(f"[Classifier] Unknown classifier type requested: {cls_type}")

        return out

    def _get_classifier_builder(self, classifier_type):
        """Dispatch based on classifier type string."""
        
        # 1. LDA
        if classifier_type == "lda":
            return LDAClassifierBuilder(
                reg_alpha=self.lda_reg_alpha, 
                device=self.device
            )

        # 2. Regular QDA (Full Rank)
        elif classifier_type == "qda":
            return RegularQDAClassifierBuilder(
                qda_reg_alpha1=self.qda_reg_alpha1,
                qda_reg_alpha2=self.qda_reg_alpha2,
                qda_reg_alpha3=self.qda_reg_alpha3,
                device=self.device
            )

        # 3. Low Rank QDA (New Type)
        elif classifier_type == "low_rank_qda":
            return LowRankQDAClassifierBuilder(
                rank=self.rank,
                qda_reg_alpha1=self.qda_reg_alpha1,
                qda_reg_alpha2=self.qda_reg_alpha2,
                qda_reg_alpha3=self.qda_reg_alpha3,
                device=self.device
            )

        # 4. SGD
        elif classifier_type == "sgd":
            return SGDClassifierBuilder(device=self.device)
            
        return None