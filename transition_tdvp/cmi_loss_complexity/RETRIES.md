# Retained retries

The first run on 11 sites, V=4, time .5 and p=0 exceeded the .001 common-input tolerance at export bond 80. No solver was called. The measured input errors at 80,112,128,160,192 were .0039124,.0018366,.0013462,.00077371,.00052101. Repeat the common input preparation at 160 if the bond-80 export misses. Keep both solver policies, time limits and signed scores unchanged. Include the failed export in prep cost on replay. This is separate from the initial bond-80 grid.

The first N=9 grid has 48 time stops. Retain all 192 initial rows for inference. Replay every stopped row with both arms and all controls at 16 s per method. Keep attempt order and identities in the new files separate. Report the extension separately. A different host can hit a different set of timeouts. Use the distributed list for a matched replication.
