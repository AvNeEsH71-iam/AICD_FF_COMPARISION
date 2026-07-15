# User input
print('What is my purpose?')
print('[1] Radius of gyration decomposition')
print('[2] Secondary structure decomposition')
choice = input()
if choice == '1':
    from Scripts.Rg_frame_sort import Rg_sort
    print('Include SAXS spectra? (Requires frames in work directory)')
    print('[1] Yes')
    print('[2] No')
    SAXS = input()
    if SAXS == '1':
        from Scripts.SAXS_spec_gen import SAXS_gen_Rg
        SAXS_gen_Rg()
    else:
        Rg_sort()
elif choice == '2':
    from Scripts.Sec_frame_sort import sec_sort
    sec_sort()
