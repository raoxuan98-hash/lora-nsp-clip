combined_results['alpha'].append(alpha)
    combined_results['id_acc'].append(res_id['accuracy'])
    combined_results['ood_acc'].append(res_ood['accuracy'])
    
    print(f"Alpha: {alpha:.1f} | ID Acc: {res_id['accuracy']:.4f} | OOD Acc: {res_ood['accuracy']:.4f}")

# %% [markdown]
# ## 9. 结果分析与绘图

# %%
plt.figure(figsize=(10, 6))
plt.plot(combined_results['alpha'], combined_results['id_acc'], 'o-', label='ID Accuracy (Mean)', color='blue')
plt.plot(combined_results['alpha'], combined_results['ood_acc'], 's-', label='OOD Accuracy (Mean)', color='red')

# 标记基准线
plt.axhline(y=combined_results['id_acc'][0], color='blue', linestyle='--', alpha=0.5, label='Zero-shot Baseline (ID)')
plt.axhline(y=combined_results['ood_acc'][0], color='red', linestyle='--', alpha=0.5, label='Zero-shot Baseline (OOD)')

plt.xlabel('Alpha (Weight of QDA)')
plt.ylabel('Accuracy')
plt.title('Trade-off between ID Specialization and OOD Generalization')
plt.grid(True)
plt.legend()
plt.show()

# 寻找最佳平衡点
# 简单的调和平均或其他标准
best_idx = np.argmax(np.array(combined_results['id_acc']) + np.array(combined_results['ood_acc']))
best_alpha = combined_results['alpha'][best_idx]
print(f"\nBest Trade-off Alpha: {best_alpha}")
print(f"ID Acc: {combined_results['id_acc'][best_idx]:.4f}")
print(f"OOD Acc: {combined_results['ood_acc'][best_idx]:.4f}")