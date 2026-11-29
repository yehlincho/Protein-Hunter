"""BindCraft benchmark targets for Protein Hunter paper Fig. 2C (bioRxiv 2025.10.10.681530).

Constructs follow BindCraft (Pacesa et al., Nature 2025, s41586-025-09429-6)
Supplementary Table 1. Ranges are UniProt numbering unless noted.
"""

FIG2C_TARGETS = {
    # BindCraft Suppl. Table 1: AF2 prediction of full-length UniProt, trimmed to 32-146 (IgV ectodomain).
    "pd1": {
        "name": "PD-1",
        "uniprot": "Q15116",
        "pdb": None,
        "range": "32-146",
        "seq": (
            "WNPPTFSPALLVVTEGDNATFTCSFSNTSESFVLNWYRMSPSNQTDKLAAFPEDRSQPGQDCRFRVTQLP"
            "NGRDFHMSVVRARRNDSGTYLCGAISLAPKAQIKESLRAELRVTE"
        ),
        "note": "BindCraft Suppl. Table 1: AF2 prediction of full-length UniProt, trimmed to 32-146 (IgV ectodomain).",
    },
    # Verbatim from experiments/multitarget_defs.py; = Q9NZQ7 19-132 IgV domain with A132K; BindCraft used 18-132.
    "pdl1": {
        "name": "PD-L1",
        "uniprot": "Q9NZQ7",
        "pdb": None,
        "range": "19-132",
        "seq": (
            "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
            "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK"
        ),
        "note": "Verbatim from experiments/multitarget_defs.py; = Q9NZQ7 19-132 IgV domain with A132K; BindCraft used 18-132.",
    },
    # BindCraft used 2LAG trimmed to 8-110; 2LAG auth numbering +27 = UniProt, so 35-137.
    "ifnar2": {
        "name": "IFNAR2",
        "uniprot": "P48551",
        "pdb": "2LAG",
        "range": "35-137",
        "seq": (
            "TDESCTFKISLRNFRSILSWELKNHSIVPTHYTLLYTIMSKPEDLKVVKNCANTTRSFCDLTDEWRSTHE"
            "AYVTVLEGFSGNTTLFSCSHNFWLAIDMSFEPP"
        ),
        "note": "BindCraft used 2LAG trimmed to 8-110; 2LAG auth numbering +27 = UniProt, so 35-137.",
    },
    # d1-d4 ectodomain region covered by 5FMV (SIFTS maps 5FMV to P08575 225-573); BindCraft split this by FN3 domain.
    "cd45": {
        "name": "CD45",
        "uniprot": "P08575",
        "pdb": "5FMV",
        "range": "225-573",
        "seq": (
            "KPTCDEKYANITVDYLYNKETKLFTAKLNVNENVECGNNTCTNNEVHNLTECKNASVSISHNSCTAPDKT"
            "LILDVPPGVEKFQLHDCTQVEKADTTICLKWKNIETFTCDTQNITYRFQCGNMIFDNKEIKLENLEPEHE"
            "YKCDSEILYNNHKFTNASKIIKTDFGSPGEPQIIFCRSEAAHQGVITWNPPQRSFHNFTLCYIKETEKDC"
            "LNLDKNLIKYDLQNLKPYTKYVLSLHAYIIAKVQRNGSAAMCHFTTKSAPPSQVWNMTVSMTSDNSMHVK"
            "CRPPRDRNGPHERYHLEVEAGNTLVRNESHKNCDFRVKDLQYSTDYTFKAYFHNGDYPGEPFILHHSTS"
        ),
        "note": "d1-d4 ectodomain region covered by 5FMV (SIFTS maps 5FMV to P08575 225-573); BindCraft split this by FN3 domain.",
    },
    # De novo beta-barrel; 9HAG chain A residues 1-112 (all ordered); C-terminal GSGWHHHHHH tag removed.
    "bbf14": {
        "name": "BBF-14",
        "uniprot": None,
        "pdb": "9HAG",
        "range": "1-112",
        "seq": (
            "MGTPLWALLGGPWRGTATYEDGTKVTLDYRYTRVSPDRLRADVTYTTPDGTTLEATVDLWKDANGVIRYH"
            "ATYPDGTSADGTLTQLDADTLLATGTYDDGTKYTVTLTRVAP"
        ),
        "note": "De novo beta-barrel; 9HAG chain A residues 1-112 (all ordered); C-terminal GSGWHHHHHH tag removed.",
    },
    # Mature chain (signal 1-17 removed); BindCraft used AF2 with 3UV1 template and listed no trim.
    "derf7": {
        "name": "Der f 7",
        "uniprot": "Q26456",
        "pdb": "3UV1",
        "range": "18-213",
        "seq": (
            "DPIHYDKITEEINKAIDDAIAAIEQSETIDPMKVPDHADKFERHVGIVDFKGELAMRNIEARGLKQMKRQ"
            "GDANVKGEEGIVKAHLLIGVHDDIVSMEYDLAYKLGDLHPTTHVISDIQDFVVALSLEISDEGNITMTSF"
            "EVRQFANVVNHIGGLSILDPIFGVLSDVLTAIFQDTVRKEMTKVLAPAFKRELEKN"
        ),
        "note": "Mature chain (signal 1-17 removed); BindCraft used AF2 with 3UV1 template and listed no trim.",
    },
    # BindCraft: AF2 dimer with 5YNY template trimmed to 25-136; matches the 5YNY crystallized construct.
    "derf21": {
        "name": "Der f 21",
        "uniprot": "B2GM84",
        "pdb": "5YNY",
        "range": "25-136",
        "seq": (
            "EDKWRNAFDHMLMEEFEEKMDQIEHGLLMLSEQYKELEKTKSKELKEQILRELTIAENYLRGALKFMQQE"
            "AKRTDLNMFERYNFETAVSTIEILVKDLAELAKKVKAVKSDD"
        ),
        "note": "BindCraft: AF2 dimer with 5YNY template trimmed to 25-136; matches the 5YNY crystallized construct.",
    },
    # Isoform Bet v 1a, full length; BindCraft used an untrimmed AF2 prediction (hotspot 24).
    "betv1": {
        "name": "Bet v 1",
        "uniprot": "P15494",
        "pdb": None,
        "range": "1-160",
        "seq": (
            "MGVFNYETETTSVIPAARLFKAFILDGDNLFPKVAPQAISSVENIEGNGGPGTIKKISFPEGFPFKYVKD"
            "RVDEVDHTNFKYNYSVIEGGPIGDTLEKISNEIKIVATPDGGSILKISNKYHTKGDHEVKAEQVKASKEM"
            "GETLLRAVESYLLAHSDAYN"
        ),
        "note": "Isoform Bet v 1a, full length; BindCraft used an untrimmed AF2 prediction (hotspot 24).",
    },
    # Bipartite REC1 domain only, two discontinuous segments concatenated; not a contiguous chain.
    "spcas9": {
        "name": "SpCas9",
        "uniprot": "Q99ZW2",
        "pdb": "4ZT0",
        "range": "96-174+306-446",
        "seq": (
            "SFFHRLEESFLVEEDKKHERHPIFGNIVDEVAYHEKYPTIYHLRKKLVDSTDKADLRLIYLALAHMIKFR"
            "GHFLIEGDLLRVNTEITKAPLSASMIKRYDEHHQDLTLLKALVRQQLPEKYKEIFFDQSKNGYAGYIDGG"
            "ASQEEFYKFIKPILEKMDGTEELLVKLNREDLLRKQRTFDNGSIPHQIHLGELHAILRRQEDFYPFLKDN"
            "REKIEKILTF"
        ),
        "note": "Bipartite REC1 domain only, two discontinuous segments concatenated; not a contiguous chain.",
    },
    # N+PIWI channel target, three discontinuous segments concatenated; BindCraft's other CbAgo target was PAZ 180-276.
    "cbago": {
        "name": "CbAgo",
        "uniprot": "P0DYD1",
        "pdb": "6QZK",
        "range": "1-175+298-343+635-689",
        "seq": (
            "MNNLTFEAFEGIGQLNELNFYKYRLIGKGQIDNVHQAIWSVKYKLQANNFFKPVFVKGEILYSLDELKVI"
            "PEFENVEVILDGNIILSISENTDIYKDVIVFYINNALKNIKDITNYRKYITKNTDEIICKSILTTNLKYQ"
            "YMKSEKGFKLQRKFKISPVVFRNGKVILYLNCSSDKMDMNYRYQTLKSFVEDIGVIKELNNLHFKNQYYT"
            "NFDFMGFESGVIEVKKNIPVKIAKVVGSNICNPIKGSYVLKNDKAFIVTTDIKDGVASPNPLKIEK"
        ),
        "note": "N+PIWI channel target, three discontinuous segments concatenated; BindCraft's other CbAgo target was PAZ 180-276.",
    },
    # Chlamydomonas reinhardtii SAS-6 N-terminal head; BindCraft: AF2 prediction trimmed to 15-160.
    "sas6": {
        "name": "SAS-6 (CrSAS-6)",
        "uniprot": "A9CQL4",
        "pdb": None,
        "range": "15-160",
        "seq": (
            "GFDLSTATTLFWRPVPVHVKQQDREDVLEELTFRILTGVAKQNHNLRILRIHISSDSDLFFLHTLEVSEE"
            "DFQSLKNDQGILVDFASFPGKIISLLEKCILAQPGDSPRFQAVLTIRGGESVFKIVEINDFKQLPHITLA"
            "FRPGND"
        ),
        "note": "Chlamydomonas reinhardtii SAS-6 N-terminal head; BindCraft: AF2 prediction trimmed to 15-160.",
    },
}

UNRESOLVED = [
    "cd45: BindCraft split the d1-d4 ectodomain 'by extracellular fibronectin domains' (hotspots d1, d2, d3, d4, d1-d2, d2-d3, d3-d4) but gave no per-domain residue ranges; the full 5FMV-mapped 225-573 region is used here instead of the individual sub-domain targets.",
    "derf7: Supplementary Table 1 lists no trim for Der f 7, so the exact construct is unstated; the mature chain 18-213 is used here and the signal-peptide boundary was taken from UniProt, not from the paper.",
    "spcas9: the REC1 target is two discontinuous segments (96-174, 306-446) concatenated here into one string; it is not an expressible contiguous construct.",
    "cbago: the N+PIWI target is three discontinuous segments (1-175, 298-343, 635-689) concatenated here; BindCraft's second CbAgo target (PAZ, 180-276) is not included as a separate entry.",
    "pdl1: the multitarget_defs.py construct ends in K where UniProt Q9NZQ7 has A132, and starts at 19 rather than BindCraft's 18; kept verbatim as instructed.",
]
