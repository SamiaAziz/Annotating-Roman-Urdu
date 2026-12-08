
### Test macro-F1: Qwen2-7B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.692 | 0.386 |     0.482 |   0.527 |   0.705 |  0.559 |
| few_shot                   | 0.782 | 0.434 |     0.605 |   0.584 |   0.833 |  0.648 |
| retrieval_few_shot         | 0.778 | 0.414 |     0.647 |   0.599 |   0.824 |  0.652 |
| calibrated_few_shot        | 0.791 | 0.456 |     0.689 |   0.627 |   0.814 |  0.675 |
| chain_of_thought           | 0.749 | 0.41  |     0.542 |   0.591 |   0.826 |  0.623 |
| self_consistency_3         | 0.76  | 0.384 |     0.579 |   0.615 |   0.816 |  0.631 |
| die_prompt                 | 0.791 | 0.444 |     0.73  |   0.627 |   0.821 |  0.683 |
| die_adaptive_eig           | 0.776 | 0.405 |     0.702 |   0.649 |   0.807 |  0.668 |
| die_without_learned_fusion | 0.775 | 0.439 |     0.688 |   0.652 |   0.835 |  0.678 |
| fixed_error_questions      | 0.776 | 0.395 |     0.744 |   0.635 |   0.807 |  0.672 |
| fixed_generic_questions    | 0.776 | 0.391 |     0.704 |   0.63  |   0.801 |  0.66  |
| random_questions           | 0.774 | 0.364 |     0.675 |   0.639 |   0.805 |  0.651 |
| adaptive_unfiltered        | 0.778 | 0.397 |     0.696 |   0.649 |   0.807 |  0.665 |
| seed_char_lr               | 0.751 | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| full_gold_char_lr          | 0.861 | 0.715 |     0.899 |   0.69  |   0.911 |  0.815 |

### Test macro-F1: Llama-3-8B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.467 | 0.409 |     0.313 |   0.596 |   0.625 |  0.482 |
| few_shot                   | 0.806 | 0.373 |     0.566 |   0.62  |   0.815 |  0.636 |
| retrieval_few_shot         | 0.804 | 0.423 |     0.652 |   0.643 |   0.803 |  0.665 |
| calibrated_few_shot        | 0.815 | 0.522 |     0.75  |   0.622 |   0.801 |  0.702 |
| chain_of_thought           | 0.806 | 0.423 |     0.536 |   0.649 |   0.784 |  0.64  |
| self_consistency_3         | 0.81  | 0.447 |     0.551 |   0.63  |   0.775 |  0.643 |
| die_prompt                 | 0.826 | 0.504 |     0.798 |   0.661 |   0.805 |  0.719 |
| die_adaptive_eig           | 0.819 | 0.457 |     0.745 |   0.674 |   0.781 |  0.695 |
| die_without_learned_fusion | 0.826 | 0.449 |     0.611 |   0.64  |   0.827 |  0.67  |
| fixed_error_questions      | 0.828 | 0.462 |     0.747 |   0.679 |   0.781 |  0.7   |
| fixed_generic_questions    | 0.826 | 0.467 |     0.734 |   0.611 |   0.776 |  0.683 |
| random_questions           | 0.818 | 0.429 |     0.673 |   0.628 |   0.796 |  0.669 |
| adaptive_unfiltered        | 0.819 | 0.463 |     0.725 |   0.674 |   0.781 |  0.692 |
| seed_char_lr               | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| full_gold_char_lr          | 0.861 | 0.715 |     0.899 |   0.69  |   0.911 |  0.815 |

### Test accuracy: Qwen2-7B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.692 | 0.602 |     0.518 |   0.538 |   0.748 |  0.62  |
| few_shot                   | 0.784 | 0.618 |     0.618 |   0.602 |   0.892 |  0.703 |
| retrieval_few_shot         | 0.779 | 0.554 |     0.658 |   0.61  |   0.88  |  0.696 |
| calibrated_few_shot        | 0.794 | 0.58  |     0.692 |   0.63  |   0.868 |  0.713 |
| chain_of_thought           | 0.763 | 0.612 |     0.58  |   0.59  |   0.892 |  0.687 |
| self_consistency_3         | 0.776 | 0.6   |     0.624 |   0.612 |   0.886 |  0.7   |
| die_prompt                 | 0.794 | 0.56  |     0.732 |   0.63  |   0.872 |  0.718 |
| die_adaptive_eig           | 0.782 | 0.482 |     0.702 |   0.65  |   0.862 |  0.696 |
| die_without_learned_fusion | 0.779 | 0.618 |     0.698 |   0.656 |   0.896 |  0.729 |
| fixed_error_questions      | 0.782 | 0.48  |     0.744 |   0.636 |   0.862 |  0.701 |
| fixed_generic_questions    | 0.782 | 0.482 |     0.704 |   0.63  |   0.856 |  0.691 |
| random_questions           | 0.78  | 0.476 |     0.674 |   0.64  |   0.858 |  0.686 |
| adaptive_unfiltered        | 0.784 | 0.478 |     0.696 |   0.65  |   0.862 |  0.694 |
| seed_char_lr               | 0.751 | 0.504 |     0.722 |   0.498 |   0.786 |  0.652 |
| full_gold_char_lr          | 0.862 | 0.778 |     0.898 |   0.69  |   0.94  |  0.834 |

### Test accuracy: Llama-3-8B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.584 | 0.582 |     0.344 |   0.594 |   0.652 |  0.551 |
| few_shot                   | 0.806 | 0.496 |     0.592 |   0.626 |   0.866 |  0.677 |
| retrieval_few_shot         | 0.804 | 0.578 |     0.67  |   0.656 |   0.852 |  0.712 |
| calibrated_few_shot        | 0.818 | 0.636 |     0.75  |   0.63  |   0.852 |  0.737 |
| chain_of_thought           | 0.806 | 0.486 |     0.568 |   0.652 |   0.844 |  0.671 |
| self_consistency_3         | 0.81  | 0.498 |     0.588 |   0.636 |   0.83  |  0.672 |
| die_prompt                 | 0.828 | 0.612 |     0.8   |   0.668 |   0.856 |  0.753 |
| die_adaptive_eig           | 0.822 | 0.52  |     0.746 |   0.678 |   0.83  |  0.719 |
| die_without_learned_fusion | 0.826 | 0.572 |     0.636 |   0.646 |   0.88  |  0.712 |
| fixed_error_questions      | 0.83  | 0.528 |     0.748 |   0.684 |   0.83  |  0.724 |
| fixed_generic_questions    | 0.828 | 0.53  |     0.736 |   0.614 |   0.826 |  0.707 |
| random_questions           | 0.82  | 0.5   |     0.676 |   0.632 |   0.844 |  0.694 |
| adaptive_unfiltered        | 0.822 | 0.538 |     0.726 |   0.678 |   0.83  |  0.719 |
| seed_char_lr               | 0.75  | 0.504 |     0.722 |   0.498 |   0.786 |  0.652 |
| full_gold_char_lr          | 0.862 | 0.778 |     0.898 |   0.69  |   0.94  |  0.834 |

### Test Cohen's kappa: Qwen2-7B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.388 | 0.349 |     0.436 |   0.314 |   0.439 |  0.385 |
| few_shot                   | 0.565 | 0.401 |     0.555 |   0.404 |   0.665 |  0.518 |
| retrieval_few_shot         | 0.556 | 0.339 |     0.601 |   0.411 |   0.648 |  0.511 |
| calibrated_few_shot        | 0.583 | 0.391 |     0.64  |   0.444 |   0.629 |  0.537 |
| chain_of_thought           | 0.513 | 0.396 |     0.509 |   0.385 |   0.652 |  0.491 |
| self_consistency_3         | 0.538 | 0.368 |     0.561 |   0.419 |   0.632 |  0.503 |
| die_prompt                 | 0.583 | 0.371 |     0.687 |   0.444 |   0.644 |  0.546 |
| die_adaptive_eig           | 0.557 | 0.288 |     0.652 |   0.475 |   0.615 |  0.517 |
| die_without_learned_fusion | 0.552 | 0.4   |     0.648 |   0.485 |   0.67  |  0.551 |
| fixed_error_questions      | 0.557 | 0.276 |     0.701 |   0.454 |   0.615 |  0.521 |
| fixed_generic_questions    | 0.557 | 0.276 |     0.655 |   0.445 |   0.605 |  0.508 |
| random_questions           | 0.553 | 0.259 |     0.62  |   0.459 |   0.612 |  0.5   |
| adaptive_unfiltered        | 0.561 | 0.283 |     0.645 |   0.475 |   0.615 |  0.516 |
| seed_char_lr               | 0.505 | 0.341 |     0.676 |   0.242 |   0.479 |  0.448 |
| full_gold_char_lr          | 0.722 | 0.658 |     0.881 |   0.536 |   0.823 |  0.724 |

### Test Cohen's kappa: Llama-3-8B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.116 | 0.348 |     0.232 |   0.393 |   0.325 |  0.283 |
| few_shot                   | 0.613 | 0.302 |     0.524 |   0.441 |   0.631 |  0.502 |
| retrieval_few_shot         | 0.609 | 0.391 |     0.615 |   0.483 |   0.609 |  0.541 |
| calibrated_few_shot        | 0.632 | 0.471 |     0.708 |   0.443 |   0.604 |  0.572 |
| chain_of_thought           | 0.614 | 0.308 |     0.496 |   0.478 |   0.571 |  0.493 |
| self_consistency_3         | 0.623 | 0.33  |     0.519 |   0.455 |   0.555 |  0.497 |
| die_prompt                 | 0.653 | 0.443 |     0.767 |   0.5   |   0.613 |  0.595 |
| die_adaptive_eig           | 0.64  | 0.344 |     0.703 |   0.516 |   0.569 |  0.554 |
| die_without_learned_fusion | 0.651 | 0.388 |     0.575 |   0.471 |   0.655 |  0.548 |
| fixed_error_questions      | 0.656 | 0.36  |     0.706 |   0.525 |   0.569 |  0.563 |
| fixed_generic_questions    | 0.653 | 0.36  |     0.692 |   0.42  |   0.559 |  0.537 |
| random_questions           | 0.637 | 0.33  |     0.622 |   0.446 |   0.598 |  0.527 |
| adaptive_unfiltered        | 0.64  | 0.356 |     0.68  |   0.516 |   0.569 |  0.552 |
| seed_char_lr               | 0.503 | 0.341 |     0.676 |   0.242 |   0.479 |  0.448 |
| full_gold_char_lr          | 0.722 | 0.658 |     0.881 |   0.536 |   0.823 |  0.724 |

### Invalid output rate (test): Qwen2-7B

| method             |   ru2 |   ru5 |   emotion |   ruecd |   toxic |
|:-------------------|------:|------:|----------:|--------:|--------:|
| chain_of_thought   | 0.001 |     0 |     0.002 |       0 |       0 |
| self_consistency_3 | 0     |     0 |     0     |       0 |       0 |

### Invalid output rate (test): Llama-3-8B

| method             |   ru2 |   ru5 |   emotion |   ruecd |   toxic |
|:-------------------|------:|------:|----------:|--------:|--------:|
| chain_of_thought   |     0 |     0 |         0 |       0 |   0.002 |
| self_consistency_3 |     0 |     0 |         0 |       0 |   0     |

### Annotation-pool macro-F1 (1000 texts): Qwen2-7B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.711 | 0.399 |     0.453 |   0.499 |   0.728 |  0.558 |
| few_shot                   | 0.774 | 0.435 |     0.572 |   0.57  |   0.85  |  0.64  |
| retrieval_few_shot         | 0.781 | 0.436 |     0.577 |   0.603 |   0.817 |  0.643 |
| calibrated_few_shot        | 0.781 | 0.451 |     0.658 |   0.624 |   0.84  |  0.671 |
| die_prompt                 | 0.781 | 0.453 |     0.718 |   0.624 |   0.832 |  0.682 |
| die_adaptive_eig           | 0.764 | 0.392 |     0.647 |   0.631 |   0.836 |  0.654 |
| die_without_learned_fusion | 0.779 | 0.447 |     0.68  |   0.61  |   0.845 |  0.672 |
| fixed_error_questions      | 0.764 | 0.409 |     0.661 |   0.618 |   0.836 |  0.657 |
| fixed_generic_questions    | 0.766 | 0.391 |     0.64  |   0.615 |   0.837 |  0.65  |
| random_questions           | 0.772 | 0.406 |     0.603 |   0.605 |   0.828 |  0.643 |
| adaptive_unfiltered        | 0.768 | 0.391 |     0.651 |   0.631 |   0.836 |  0.655 |
| seed_char_lr               | 0.746 | 0.456 |     0.707 |   0.476 |   0.764 |  0.63  |

### Annotation-pool macro-F1 (1000 texts): Llama-3-8B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| zero_shot                  | 0.493 | 0.406 |     0.284 |   0.573 |   0.613 |  0.474 |
| few_shot                   | 0.813 | 0.396 |     0.524 |   0.56  |   0.815 |  0.622 |
| retrieval_few_shot         | 0.8   | 0.43  |     0.621 |   0.604 |   0.816 |  0.654 |
| calibrated_few_shot        | 0.827 | 0.507 |     0.696 |   0.566 |   0.808 |  0.681 |
| die_prompt                 | 0.808 | 0.477 |     0.735 |   0.646 |   0.829 |  0.699 |
| die_adaptive_eig           | 0.831 | 0.44  |     0.683 |   0.623 |   0.787 |  0.673 |
| die_without_learned_fusion | 0.82  | 0.416 |     0.569 |   0.583 |   0.83  |  0.644 |
| fixed_error_questions      | 0.829 | 0.449 |     0.678 |   0.632 |   0.787 |  0.675 |
| fixed_generic_questions    | 0.831 | 0.452 |     0.689 |   0.586 |   0.791 |  0.67  |
| random_questions           | 0.825 | 0.436 |     0.662 |   0.574 |   0.804 |  0.66  |
| adaptive_unfiltered        | 0.831 | 0.439 |     0.684 |   0.623 |   0.787 |  0.673 |
| seed_char_lr               | 0.731 | 0.456 |     0.707 |   0.476 |   0.764 |  0.627 |

### Downstream TF-IDF/LR macro-F1: Qwen2-7B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| seed_only                  | 0.751 | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| zero_shot                  | 0.776 | 0.503 |     0.728 |   0.503 |   0.73  |  0.648 |
| few_shot                   | 0.784 | 0.51  |     0.763 |   0.531 |   0.779 |  0.673 |
| retrieval_few_shot         | 0.799 | 0.46  |     0.756 |   0.57  |   0.786 |  0.674 |
| calibrated_few_shot        | 0.786 | 0.512 |     0.77  |   0.551 |   0.785 |  0.681 |
| die_prompt                 | 0.786 | 0.512 |     0.796 |   0.551 |   0.799 |  0.689 |
| die_adaptive_eig           | 0.761 | 0.461 |     0.764 |   0.57  |   0.786 |  0.668 |
| die_without_learned_fusion | 0.781 | 0.505 |     0.767 |   0.592 |   0.795 |  0.688 |
| fixed_error_questions      | 0.761 | 0.427 |     0.759 |   0.573 |   0.786 |  0.661 |
| fixed_generic_questions    | 0.764 | 0.438 |     0.763 |   0.548 |   0.782 |  0.659 |
| random_questions           | 0.775 | 0.48  |     0.764 |   0.549 |   0.78  |  0.67  |
| adaptive_unfiltered        | 0.76  | 0.449 |     0.764 |   0.57  |   0.786 |  0.666 |
| seed_char_lr               | 0.766 | 0.493 |     0.717 |   0.514 |   0.695 |  0.637 |
| gold_oracle                | 0.812 | 0.626 |     0.811 |   0.526 |   0.815 |  0.718 |

### Downstream TF-IDF/LR macro-F1: Llama-3-8B

| method                     |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:---------------------------|------:|------:|----------:|--------:|--------:|-------:|
| seed_only                  | 0.75  | 0.467 |     0.716 |   0.488 |   0.733 |  0.631 |
| zero_shot                  | 0.625 | 0.525 |     0.62  |   0.558 |   0.694 |  0.605 |
| few_shot                   | 0.78  | 0.507 |     0.722 |   0.528 |   0.83  |  0.673 |
| retrieval_few_shot         | 0.78  | 0.512 |     0.763 |   0.548 |   0.812 |  0.683 |
| calibrated_few_shot        | 0.799 | 0.542 |     0.777 |   0.564 |   0.818 |  0.7   |
| die_prompt                 | 0.819 | 0.532 |     0.78  |   0.563 |   0.822 |  0.703 |
| die_adaptive_eig           | 0.801 | 0.483 |     0.786 |   0.576 |   0.799 |  0.689 |
| die_without_learned_fusion | 0.78  | 0.515 |     0.738 |   0.547 |   0.826 |  0.681 |
| fixed_error_questions      | 0.801 | 0.488 |     0.794 |   0.592 |   0.799 |  0.695 |
| fixed_generic_questions    | 0.805 | 0.478 |     0.785 |   0.575 |   0.799 |  0.689 |
| random_questions           | 0.801 | 0.508 |     0.779 |   0.557 |   0.82  |  0.693 |
| adaptive_unfiltered        | 0.801 | 0.461 |     0.781 |   0.576 |   0.799 |  0.683 |
| seed_char_lr               | 0.75  | 0.493 |     0.717 |   0.514 |   0.695 |  0.634 |
| gold_oracle                | 0.81  | 0.626 |     0.811 |   0.526 |   0.815 |  0.718 |

### Macro-F1 after each adaptive question (Bayes update, no fusion)

|               |   ru2 |   ru5 |   emotion |   ruecd |   toxic |   mean |
|:--------------|------:|------:|----------:|--------:|--------:|-------:|
| ('llama3', 0) | 0.806 | 0.373 |     0.566 |   0.62  |   0.815 |  0.636 |
| ('llama3', 1) | 0.826 | 0.369 |     0.601 |   0.628 |   0.83  |  0.651 |
| ('llama3', 2) | 0.806 | 0.408 |     0.614 |   0.634 |   0.84  |  0.661 |
| ('llama3', 3) | 0.826 | 0.449 |     0.611 |   0.64  |   0.827 |  0.67  |
| ('qwen2', 0)  | 0.782 | 0.434 |     0.605 |   0.584 |   0.833 |  0.648 |
| ('qwen2', 1)  | 0.781 | 0.435 |     0.643 |   0.612 |   0.837 |  0.661 |
| ('qwen2', 2)  | 0.773 | 0.451 |     0.678 |   0.641 |   0.836 |  0.676 |
| ('qwen2', 3)  | 0.775 | 0.439 |     0.688 |   0.652 |   0.835 |  0.678 |

### DiE configuration chosen by 5-fold CV on the human seed

| model   | task    |   seed | questions   |    C |
|:--------|:--------|-------:|:------------|-----:|
| qwen2   | ru2     |     42 | few+none    | 1    |
| qwen2   | ru2     |     43 | few+none    | 0.03 |
| qwen2   | ru5     |     42 | multi+none  | 0.3  |
| qwen2   | emotion |     42 | few+err6    | 0.1  |
| qwen2   | ruecd   |     42 | few+none    | 1    |
| qwen2   | toxic   |     42 | multi+none  | 0.1  |
| llama3  | ru2     |     42 | multi+all   | 1    |
| llama3  | ru5     |     42 | multi+err6  | 0.03 |
| llama3  | emotion |     42 | multi+err3  | 1    |
| llama3  | ruecd   |     42 | multi+err3  | 0.3  |
| llama3  | toxic   |     42 | multi+err3  | 0.3  |

Seeds: [42, 43]. All tables above are means over seeds.

### Test macro-F1, mean ± SD over seeds: Qwen2-7B

| method              | ru2           | ru5           | emotion       | ruecd         | toxic         |
|:--------------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| few_shot            | 0.782 ± 0.016 | 0.434 ± 0.000 | 0.605 ± 0.000 | 0.584 ± 0.000 | 0.833 ± 0.000 |
| calibrated_few_shot | 0.791 ± 0.008 | 0.456 ± 0.000 | 0.689 ± 0.000 | 0.627 ± 0.000 | 0.814 ± 0.000 |
| chain_of_thought    | 0.749 ± 0.008 | 0.410 ± 0.000 | 0.542 ± 0.000 | 0.591 ± 0.000 | 0.826 ± 0.000 |
| self_consistency_3  | 0.760 ± 0.003 | 0.384 ± 0.000 | 0.579 ± 0.000 | 0.615 ± 0.000 | 0.816 ± 0.000 |
| die_adaptive_eig    | 0.776 ± 0.010 | 0.405 ± 0.000 | 0.702 ± 0.000 | 0.649 ± 0.000 | 0.807 ± 0.000 |
| die_prompt          | 0.791 ± 0.008 | 0.444 ± 0.000 | 0.730 ± 0.000 | 0.627 ± 0.000 | 0.821 ± 0.000 |

### Test macro-F1, mean ± SD over seeds: Llama-3-8B

| method              | ru2           | ru5           | emotion       | ruecd         | toxic         |
|:--------------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| few_shot            | 0.806 ± 0.000 | 0.373 ± 0.000 | 0.566 ± 0.000 | 0.620 ± 0.000 | 0.815 ± 0.000 |
| calibrated_few_shot | 0.815 ± 0.000 | 0.522 ± 0.000 | 0.750 ± 0.000 | 0.622 ± 0.000 | 0.801 ± 0.000 |
| chain_of_thought    | 0.806 ± 0.000 | 0.423 ± 0.000 | 0.536 ± 0.000 | 0.649 ± 0.000 | 0.784 ± 0.000 |
| self_consistency_3  | 0.810 ± 0.000 | 0.447 ± 0.000 | 0.551 ± 0.000 | 0.630 ± 0.000 | 0.775 ± 0.000 |
| die_adaptive_eig    | 0.819 ± 0.000 | 0.457 ± 0.000 | 0.745 ± 0.000 | 0.674 ± 0.000 | 0.781 ± 0.000 |
| die_prompt          | 0.826 ± 0.000 | 0.504 ± 0.000 | 0.798 ± 0.000 | 0.661 ± 0.000 | 0.805 ± 0.000 |

### DiE minus reference: mean ΔF1 over seeds; seeds where Holm-McNemar p<.05: Qwen2-7B

| reference                  | ru2                            | ru5                            | emotion                        | ruecd                          | toxic                          |
|:---------------------------|:-------------------------------|:-------------------------------|:-------------------------------|:-------------------------------|:-------------------------------|
| adaptive_unfiltered        | +0.013 (better 0/2, worse 0/2) | +0.047 (better 1/1, worse 0/1) | +0.034 (better 0/1, worse 0/1) | -0.022 (better 0/1, worse 0/1) | +0.015 (better 0/1, worse 0/1) |
| calibrated_few_shot        | +0.000 (better 0/2, worse 0/2) | -0.012 (better 0/1, worse 0/1) | +0.040 (better 0/1, worse 0/1) | +0.000 (better 0/1, worse 0/1) | +0.008 (better 0/1, worse 0/1) |
| chain_of_thought           | +0.042 (better 0/2, worse 0/2) | +0.034 (better 0/1, worse 0/1) | +0.187 (better 1/1, worse 0/1) | +0.036 (better 0/1, worse 0/1) | -0.004 (better 0/1, worse 0/1) |
| die_adaptive_eig           | +0.015 (better 0/2, worse 0/2) | +0.039 (better 1/1, worse 0/1) | +0.027 (better 0/1, worse 0/1) | -0.022 (better 0/1, worse 0/1) | +0.015 (better 0/1, worse 0/1) |
| die_without_learned_fusion | +0.016 (better 0/2, worse 0/2) | +0.005 (better 1/1, worse 0/1) | +0.041 (better 0/1, worse 0/1) | -0.025 (better 0/1, worse 0/1) | -0.014 (better 0/1, worse 0/1) |
| few_shot                   | +0.009 (better 0/2, worse 0/2) | +0.009 (better 1/1, worse 0/1) | +0.124 (better 1/1, worse 0/1) | +0.043 (better 0/1, worse 0/1) | -0.011 (better 0/1, worse 0/1) |
| fixed_error_questions      | +0.015 (better 0/2, worse 0/2) | +0.048 (better 1/1, worse 0/1) | -0.014 (better 0/1, worse 0/1) | -0.009 (better 0/1, worse 0/1) | +0.015 (better 0/1, worse 0/1) |
| fixed_generic_questions    | +0.015 (better 0/2, worse 0/2) | +0.053 (better 1/1, worse 0/1) | +0.026 (better 0/1, worse 0/1) | -0.003 (better 0/1, worse 0/1) | +0.020 (better 0/1, worse 0/1) |
| full_gold_char_lr          | -0.070 (better 0/2, worse 2/2) | -0.272 (better 0/1, worse 1/1) | -0.169 (better 0/1, worse 1/1) | -0.063 (better 0/1, worse 0/1) | -0.090 (better 0/1, worse 1/1) |
| random_questions           | +0.017 (better 0/2, worse 0/2) | +0.080 (better 1/1, worse 0/1) | +0.054 (better 0/1, worse 0/1) | -0.012 (better 0/1, worse 0/1) | +0.017 (better 0/1, worse 0/1) |
| retrieval_few_shot         | +0.013 (better 0/2, worse 0/2) | +0.030 (better 0/1, worse 0/1) | +0.083 (better 1/1, worse 0/1) | +0.028 (better 0/1, worse 0/1) | -0.003 (better 0/1, worse 0/1) |
| seed_char_lr               | +0.040 (better 0/2, worse 0/2) | -0.023 (better 0/1, worse 0/1) | +0.013 (better 0/1, worse 0/1) | +0.139 (better 1/1, worse 0/1) | +0.089 (better 1/1, worse 0/1) |
| self_consistency_3         | +0.031 (better 0/2, worse 0/2) | +0.059 (better 0/1, worse 0/1) | +0.150 (better 1/1, worse 0/1) | +0.012 (better 0/1, worse 0/1) | +0.006 (better 0/1, worse 0/1) |
| zero_shot                  | +0.099 (better 2/2, worse 0/2) | +0.058 (better 0/1, worse 0/1) | +0.247 (better 1/1, worse 0/1) | +0.099 (better 1/1, worse 0/1) | +0.116 (better 1/1, worse 0/1) |

### DiE minus reference: mean ΔF1 over seeds; seeds where Holm-McNemar p<.05: Llama-3-8B

| reference                  | ru2                            | ru5                            | emotion                        | ruecd                          | toxic                          |
|:---------------------------|:-------------------------------|:-------------------------------|:-------------------------------|:-------------------------------|:-------------------------------|
| adaptive_unfiltered        | +0.006 (better 0/1, worse 0/1) | +0.041 (better 1/1, worse 0/1) | +0.073 (better 1/1, worse 0/1) | -0.013 (better 0/1, worse 0/1) | +0.024 (better 0/1, worse 0/1) |
| calibrated_few_shot        | +0.011 (better 0/1, worse 0/1) | -0.018 (better 0/1, worse 0/1) | +0.048 (better 1/1, worse 0/1) | +0.039 (better 0/1, worse 0/1) | +0.004 (better 0/1, worse 0/1) |
| chain_of_thought           | +0.020 (better 0/1, worse 0/1) | +0.082 (better 1/1, worse 0/1) | +0.262 (better 1/1, worse 0/1) | +0.012 (better 0/1, worse 0/1) | +0.021 (better 0/1, worse 0/1) |
| die_adaptive_eig           | +0.006 (better 0/1, worse 0/1) | +0.048 (better 1/1, worse 0/1) | +0.054 (better 1/1, worse 0/1) | -0.013 (better 0/1, worse 0/1) | +0.024 (better 0/1, worse 0/1) |
| die_without_learned_fusion | +0.000 (better 0/1, worse 0/1) | +0.056 (better 0/1, worse 0/1) | +0.188 (better 1/1, worse 0/1) | +0.021 (better 0/1, worse 0/1) | -0.023 (better 0/1, worse 0/1) |
| few_shot                   | +0.020 (better 0/1, worse 0/1) | +0.131 (better 1/1, worse 0/1) | +0.233 (better 1/1, worse 0/1) | +0.040 (better 0/1, worse 0/1) | -0.010 (better 0/1, worse 0/1) |
| fixed_error_questions      | -0.002 (better 0/1, worse 0/1) | +0.042 (better 1/1, worse 0/1) | +0.051 (better 1/1, worse 0/1) | -0.019 (better 0/1, worse 0/1) | +0.024 (better 0/1, worse 0/1) |
| fixed_generic_questions    | +0.000 (better 0/1, worse 0/1) | +0.038 (better 1/1, worse 0/1) | +0.064 (better 1/1, worse 0/1) | +0.050 (better 0/1, worse 0/1) | +0.029 (better 0/1, worse 0/1) |
| full_gold_char_lr          | -0.035 (better 0/1, worse 0/1) | -0.211 (better 0/1, worse 1/1) | -0.100 (better 0/1, worse 1/1) | -0.029 (better 0/1, worse 0/1) | -0.107 (better 0/1, worse 1/1) |
| random_questions           | +0.008 (better 0/1, worse 0/1) | +0.076 (better 1/1, worse 0/1) | +0.125 (better 1/1, worse 0/1) | +0.033 (better 0/1, worse 0/1) | +0.009 (better 0/1, worse 0/1) |
| retrieval_few_shot         | +0.022 (better 0/1, worse 0/1) | +0.081 (better 0/1, worse 0/1) | +0.146 (better 1/1, worse 0/1) | +0.018 (better 0/1, worse 0/1) | +0.002 (better 0/1, worse 0/1) |
| seed_char_lr               | +0.076 (better 1/1, worse 0/1) | +0.037 (better 1/1, worse 0/1) | +0.082 (better 1/1, worse 0/1) | +0.173 (better 1/1, worse 0/1) | +0.072 (better 1/1, worse 0/1) |
| self_consistency_3         | +0.016 (better 0/1, worse 0/1) | +0.057 (better 1/1, worse 0/1) | +0.247 (better 1/1, worse 0/1) | +0.031 (better 0/1, worse 0/1) | +0.030 (better 0/1, worse 0/1) |
| zero_shot                  | +0.359 (better 1/1, worse 0/1) | +0.095 (better 0/1, worse 0/1) | +0.486 (better 1/1, worse 0/1) | +0.065 (better 1/1, worse 0/1) | +0.180 (better 1/1, worse 0/1) |

### Across tasks × seeds: DiE vs reference (Wilcoxon signed-rank on per-run macro-F1)

| model | reference | mean ΔF1 | DiE wins / runs | p |
|---|---|---|---|---|
| Qwen2-7B | few_shot | +0.030 | 5 / 6 | 0.156 |
| Qwen2-7B | calibrated_few_shot | +0.006 | 2 / 6 | 0.750 |
| Qwen2-7B | chain_of_thought | +0.056 | 5 / 6 | 0.062 |
| Qwen2-7B | self_consistency_3 | +0.048 | 6 / 6 | 0.031 |
| Qwen2-7B | die_adaptive_eig | +0.015 | 5 / 6 | 0.156 |
| Llama-3-8B | few_shot | +0.083 | 4 / 5 | 0.125 |
| Llama-3-8B | calibrated_few_shot | +0.017 | 4 / 5 | 0.312 |
| Llama-3-8B | chain_of_thought | +0.079 | 5 / 5 | 0.062 |
| Llama-3-8B | self_consistency_3 | +0.076 | 5 / 5 | 0.062 |
| Llama-3-8B | die_adaptive_eig | +0.024 | 4 / 5 | 0.188 |
